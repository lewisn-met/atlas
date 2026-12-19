/*
 * (C) Crown Copyright 2024 Met Office
 *
 * This software is licensed under the terms of the Apache Licence Version 2.0
 * which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
 */

#pragma once

#include <array>
#include <iomanip>
#include <limits>
#include <sstream>
#include <tuple>
#include <type_traits>
#include <vector>

#include "atlas/array/ArrayView.h"
#include "atlas/array/LocalView.h"
#include "atlas/array/helpers/ArrayForEach.h"
#include "atlas/interpolation/method/sphericalvector/Types.h"
#include "atlas/parallel/omp/omp.h"

namespace atlas {
namespace interpolation {
namespace method {
namespace detail {

/// @brief   Helper class to perform complex matrix multiplications
///
/// @details Performs matrix multiplication between fields of 2-vectors or
///          3-vectors. Each vector is supplied as an array of per-component
///          views of Rank 1 (horizontal) or Rank 2 (horizontal, level). The
///          components may be separate fields or strided slices of a single
///          packed field. Each target row is accumulated in a small local
///          buffer and written once, component by component.
template <bool InitialiseTarget>
class ComplexMatrixMultiply {
 public:
  ComplexMatrixMultiply() = default;

  /// @brief   Construct object from sparse matrices.
  ///
  /// @details complexWeights is a SparseMatrix of weights. realWeights is a
  ///          SparseMatrix containing the magnitudes of the elements of
  ///          complexWeights. Optional columnSigns and rowSigns (+1 or -1 per
  ///          column or row) multiply the complex weights; they are used to
  ///          reverse the horizontal frame at pole-halo points. Sign vectors
  ///          must outlive this object.
  ComplexMatrixMultiply(const ComplexMatrix& complexWeights,
                        const RealMatrix& realWeights,
                        const std::vector<Real>* columnSigns = nullptr,
                        const std::vector<Real>* rowSigns = nullptr)
      : complexWeightsPtr_{&complexWeights},
        realWeightsPtr_{&realWeights},
        columnSignsPtr_{columnSigns},
        rowSignsPtr_{rowSigns} {
    ATLAS_ASSERT(!columnSignsPtr_ || static_cast<Index>(columnSignsPtr_->size()) ==
                                         complexWeightsPtr_->cols());
    ATLAS_ASSERT(!rowSignsPtr_ || static_cast<Index>(rowSignsPtr_->size()) ==
                                      complexWeightsPtr_->rows());
    if constexpr (ATLAS_BUILD_TYPE_DEBUG) {
      ATLAS_ASSERT(complexWeightsPtr_->rows() == realWeightsPtr_->rows());
      ATLAS_ASSERT(complexWeightsPtr_->cols() == realWeightsPtr_->cols());
      ATLAS_ASSERT(complexWeightsPtr_->nonZeros() ==
                   realWeightsPtr_->nonZeros());
      for (auto rowIndex = Index{0}; rowIndex < complexWeightsPtr_->rows();
           ++rowIndex) {
        for (auto [complexRowIter, realRowIter] = rowIters(rowIndex);
             complexRowIter; ++complexRowIter, ++realRowIter) {
          ATLAS_ASSERT(realRowIter);
          ATLAS_ASSERT(realRowIter.row() == complexRowIter.row());
          ATLAS_ASSERT(realRowIter.col() == complexRowIter.col());
          // tinyNum ~= 2.3e-13 for double.
          constexpr auto tinyNum = 1024 * std::numeric_limits<Real>::epsilon();
          const auto complexMagnitude = std::abs(complexRowIter.value());
          const auto realValue = std::abs(realRowIter.value());
          const auto error = std::abs(complexMagnitude - realValue);

          const auto printError = [&]() {
            auto strStream = std::ostringstream{};
            strStream << "Error complex components: ";
            strStream << std::setprecision(19) << error;
            return strStream.str();
          };
          ATLAS_ASSERT(error < tinyNum, printError());
        }
      }
    }
  }

  /// @brief   Construct object from sparse matrices and a precomputed list of
  ///          non-empty rows.
  ///
  /// @details Only rows listed in nonEmptyRows are visited during apply. This
  ///          is only valid when the target is not initialised, as empty
  ///          rows then leave the target unchanged. nonEmptyRows must outlive
  ///          this object and should be generated with nonEmptyRows().
  ComplexMatrixMultiply(const ComplexMatrix& complexWeights,
                        const RealMatrix& realWeights,
                        const std::vector<Index>& nonEmptyRows,
                        const std::vector<Real>* columnSigns = nullptr,
                        const std::vector<Real>* rowSigns = nullptr)
      : ComplexMatrixMultiply(complexWeights, realWeights, columnSigns,
                              rowSigns) {
    static_assert(!InitialiseTarget,
                  "Skipping empty rows requires InitialiseTarget == false");
    nonEmptyRowsPtr_ = &nonEmptyRows;
  }

  /// @brief Return the indices of rows containing at least one entry.
  static std::vector<Index> nonEmptyRows(const ComplexMatrix& weights) {
    auto rows = std::vector<Index>{};
    for (auto rowIndex = Index{0}; rowIndex < weights.rows(); ++rowIndex) {
      if (weights.rowIter(rowIndex)) {
        rows.push_back(rowIndex);
      }
    }
    return rows;
  }

  /// @brief   Apply complex matrix vector multiplication.
  ///
  /// @details Multiply weights by the elements in sourceViews to give
  ///          elements in targetViews. complexWeights are applied to the
  ///          horizontal components (0, 1) of each vector. For 3-vectors,
  ///          realWeights are additionally applied to the vertical component
  ///          (2).
  template <typename SourceView, typename TargetView, std::size_t NComponents>
  void apply(const std::array<SourceView, NComponents>& sourceViews,
             std::array<TargetView, NComponents>& targetViews) const {
    static_assert(NComponents == 2 || NComponents == 3,
                  "Number of vector components must be 2 or 3");
    constexpr auto Rank = SourceView::rank();
    static_assert(Rank == 1 || Rank == 2, "Component views must be rank 1 or 2");
    static_assert(TargetView::rank() == Rank,
                  "Source and target component views must have equal rank");
    using Value = typename TargetView::value_type;
    constexpr auto threeVector = NComponents == 3;

    const auto nLevels = idx_t{Rank == 2 ? sourceViews[0].shape(1) : 1};
    if constexpr (Rank == 2) {
      ATLAS_ASSERT(targetViews[0].shape(1) == nLevels);
    }

    // Single level: accumulate each target row in registers.
    if (nLevels == 1) {
      forEachRow([&](int) {
        return [&](Index rowIndex) {
          auto sums = std::array<Value, NComponents>{};
          for (std::size_t c = 0; c < NComponents; ++c) {
            sums[c] =
                InitialiseTarget ? Value{0} : element(targetViews[c], rowIndex, 0);
          }
          forEachEntry<threeVector>(
              rowIndex, [&](Index colIndex, Complex complexWeight,
                            Real realWeight) {
                const auto targetVector =
                    complexWeight *
                    Complex(element(sourceViews[0], colIndex, 0),
                            element(sourceViews[1], colIndex, 0));
                sums[0] += targetVector.real();
                sums[1] += targetVector.imag();
                if constexpr (threeVector) {
                  sums[2] += realWeight * element(sourceViews[2], colIndex, 0);
                }
              });
          for (std::size_t c = 0; c < NComponents; ++c) {
            element(targetViews[c], rowIndex, 0) = sums[c];
          }
        };
      });
      return;
    }

    // Multiple levels. Separate component target arrays can conflict in the
    // cache when written together, so rows with at least minBufferedEntries
    // entries are accumulated in a per-thread buffer and each component is
    // written once. Below that, copying the row into and out of the buffer
    // costs more than it saves. Packed (interleaved) targets share cache lines
    // and are always updated directly. The order of operations is the same on
    // all paths.
    constexpr auto bufferRows =
        std::is_same_v<TargetView, array::ArrayView<Value, Rank>>;
    constexpr auto lineSize = idx_t{64 / sizeof(Value)};
    const auto bufferSize =
        bufferRows ? (NComponents * nLevels + lineSize - 1) / lineSize *
                             lineSize +
                         lineSize
                   : idx_t{0};
    auto buffers = std::vector<Value>(bufferSize * atlas_omp_get_max_threads());

    forEachRow([&](int threadIndex) {
      auto* sums = buffers.data() + bufferSize * threadIndex;
      return [&, sums](Index rowIndex) {
        if (!bufferRows || hasFewerEntries(rowIndex, minBufferedEntries)) {
          if constexpr (InitialiseTarget) {
            for (auto& targetView : targetViews) {
              for (auto level = idx_t{0}; level < nLevels; ++level) {
                element(targetView, rowIndex, level) = Value{0};
              }
            }
          }
          forEachEntry<threeVector>(
              rowIndex, [&](Index colIndex, Complex complexWeight,
                            Real realWeight) {
                for (auto level = idx_t{0}; level < nLevels; ++level) {
                  const auto targetVector =
                      complexWeight *
                      Complex(element(sourceViews[0], colIndex, level),
                              element(sourceViews[1], colIndex, level));
                  element(targetViews[0], rowIndex, level) +=
                      targetVector.real();
                  element(targetViews[1], rowIndex, level) +=
                      targetVector.imag();
                }
                if constexpr (threeVector) {
                  for (auto level = idx_t{0}; level < nLevels; ++level) {
                    element(targetViews[2], rowIndex, level) +=
                        realWeight * element(sourceViews[2], colIndex, level);
                  }
                }
              });
          return;
        }

        for (std::size_t c = 0; c < NComponents; ++c) {
          auto* componentSums = sums + c * nLevels;
          for (auto level = idx_t{0}; level < nLevels; ++level) {
            componentSums[level] =
                InitialiseTarget ? Value{0}
                                 : element(targetViews[c], rowIndex, level);
          }
        }
        forEachEntry<threeVector>(
            rowIndex, [&](Index colIndex, Complex complexWeight,
                          Real realWeight) {
              auto* uSums = sums;
              auto* vSums = sums + nLevels;
              for (auto level = idx_t{0}; level < nLevels; ++level) {
                const auto targetVector =
                    complexWeight *
                    Complex(element(sourceViews[0], colIndex, level),
                            element(sourceViews[1], colIndex, level));
                uSums[level] += targetVector.real();
                vSums[level] += targetVector.imag();
              }
              if constexpr (threeVector) {
                auto* wSums = sums + 2 * nLevels;
                for (auto level = idx_t{0}; level < nLevels; ++level) {
                  wSums[level] +=
                      realWeight * element(sourceViews[2], colIndex, level);
                }
              }
            });
        for (std::size_t c = 0; c < NComponents; ++c) {
          const auto* componentSums = sums + c * nLevels;
          for (auto level = idx_t{0}; level < nLevels; ++level) {
            element(targetViews[c], rowIndex, level) = componentSums[level];
          }
        }
      };
    });
  }

 private:
  /// @brief Visit each row index in parallel. makeRowFunctor(threadIndex) is
  ///        called once per thread and returns the functor applied to each of
  ///        that thread's rows. Visits only the precomputed non-empty rows
  ///        when available.
  template <typename MakeRowFunctor>
  void forEachRow(const MakeRowFunctor& makeRowFunctor) const {
    atlas_omp_parallel {
      const auto rowFunctor = makeRowFunctor(atlas_omp_get_thread_num());
      if (nonEmptyRowsPtr_ != nullptr) {
        const auto& rows = *nonEmptyRowsPtr_;
        const auto nRows = static_cast<Index>(rows.size());
        atlas_omp_for(auto i = Index{0}; i < nRows; ++i) {
          rowFunctor(rows[i]);
        }
      } else {
        const auto nRows = complexWeightsPtr_->rows();
        atlas_omp_for(auto rowIndex = Index{0}; rowIndex < nRows; ++rowIndex) {
          rowFunctor(rowIndex);
        }
      }
    }
  }

  /// @brief Return true if a row has fewer than nEntries entries.
  bool hasFewerEntries(Index rowIndex, int nEntries) const {
    auto rowIter = complexWeightsPtr_->rowIter(rowIndex);
    for (auto entry = 0; entry < nEntries; ++entry, ++rowIter) {
      if (!rowIter) {
        return true;
      }
    }
    return false;
  }

  /// @brief Return the element of a rank 1 or rank 2 view at (index, level).
  template <typename View>
  static decltype(auto) element(View& view, Index index, idx_t level) {
    if constexpr (std::decay_t<View>::rank() == 1) {
      return view(index);
    } else {
      return view(index, level);
    }
  }

  /// @brief Call entryFunctor(colIndex, complexWeight, realWeight) for each
  ///        entry in a row, with signs applied to the complex weight.
  ///        realWeight is only read when WithReal is true.
  template <bool WithReal, typename EntryFunctor>
  void forEachEntry(Index rowIndex, const EntryFunctor& entryFunctor) const {
    const auto rowSign =
        rowSignsPtr_ != nullptr ? (*rowSignsPtr_)[rowIndex] : Real{1};
    const auto signedWeight = [&](Index colIndex, Complex complexWeight) {
      if (rowSignsPtr_ != nullptr) {
        complexWeight *= rowSign;
      }
      if (columnSignsPtr_ != nullptr) {
        complexWeight *= (*columnSignsPtr_)[colIndex];
      }
      return complexWeight;
    };
    if constexpr (WithReal) {
      for (auto [complexRowIter, realRowIter] = rowIters(rowIndex);
           complexRowIter; ++complexRowIter, ++realRowIter) {
        const auto colIndex = complexRowIter.col();
        entryFunctor(colIndex, signedWeight(colIndex, complexRowIter.value()),
                     realRowIter.value());
      }
    } else {
      for (auto complexRowIter = complexWeightsPtr_->rowIter(rowIndex);
           complexRowIter; ++complexRowIter) {
        const auto colIndex = complexRowIter.col();
        entryFunctor(colIndex, signedWeight(colIndex, complexRowIter.value()),
                     Real{0});
      }
    }
  }

  /// @brief Return a pair of complex and real row iterators
  std::pair<ComplexMatrix::RowIter, RealMatrix::RowIter> rowIters(
      Index rowIndex) const {
    return std::make_pair(complexWeightsPtr_->rowIter(rowIndex),
                          realWeightsPtr_->rowIter(rowIndex));
  }

  /// Minimum entries in a multi-level row for it to be accumulated in a
  /// buffer. Chosen from benchmarks: TL rows (bilinear stencils) have at
  /// least 4 entries; most adjoint rows for observation operators have fewer.
  static constexpr int minBufferedEntries = 4;

  const ComplexMatrix* complexWeightsPtr_{};
  const RealMatrix* realWeightsPtr_{};
  const std::vector<Index>* nonEmptyRowsPtr_{};
  const std::vector<Real>* columnSignsPtr_{};
  const std::vector<Real>* rowSignsPtr_{};
};

}  // namespace detail
}  // namespace method
}  // namespace interpolation
}  // namespace atlas
