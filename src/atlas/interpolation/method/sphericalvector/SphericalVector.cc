/*
 * (C) Crown Copyright 2024 Met Office
 *
 * This software is licensed under the terms of the Apache Licence Version 2.0
 * which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
 */

#include <array>
#include <cmath>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "atlas/interpolation/method/sphericalvector/SphericalVector.h"

#include "atlas/array/ArrayView.h"
#include "atlas/array/Range.h"
#include "atlas/field/Field.h"
#include "atlas/field/FieldSet.h"
#include "atlas/functionspace/StructuredColumns.h"
#include "atlas/interpolation/Cache.h"
#include "atlas/interpolation/Interpolation.h"
#include "atlas/interpolation/method/MethodFactory.h"
#include "atlas/interpolation/method/sphericalvector/ComplexMatrixMultiply.h"
#include "atlas/interpolation/method/sphericalvector/Types.h"
#include "atlas/parallel/omp/omp.h"
#include "atlas/runtime/Exception.h"
#include "atlas/runtime/Trace.h"
#include "atlas/util/Constants.h"
#include "atlas/util/Geometry.h"
#include "eckit/config/LocalConfiguration.h"

namespace atlas {
namespace interpolation {
namespace method {

namespace {
MethodBuilder<SphericalVector> __builder("spherical-vector");

using detail::Index;
using detail::Real;
using detail::VectorFields;

bool isPackedVector(const Field& field) {
  return field.metadata().getString("type", "") == "vector";
}

// One entry of a field set as seen by the vector kernel: a single field
// (scalar or packed vector), or the components of a vector field.
struct FieldGroup {
  VectorFields vector{};
  bool isComponents{false};
};

// Groups fields tagged with "vector_component" metadata by vector field name,
// ordered by component index. Other fields form single-field groups, marked
// packed if they have "type" metadata "vector". Group order is the order of
// first appearance in fieldSet, matching util::pack_vector_fields.
std::vector<FieldGroup> groupFields(const FieldSet& fieldSet) {
  auto groups = std::vector<FieldGroup>{};
  auto groupIndices = std::map<std::string, std::size_t>{};
  for (const auto& field : fieldSet) {
    auto vectorFieldName = std::string{};
    if (!field.metadata().get("vector_component.vector_field_name",
                              vectorFieldName)) {
      groups.push_back(FieldGroup{VectorFields{{field}, isPackedVector(field)},
                                  false});
      continue;
    }
    const auto [groupIter, inserted] =
        groupIndices.try_emplace(vectorFieldName, groups.size());
    if (inserted) {
      groups.push_back(FieldGroup{VectorFields{}, true});
    }
    groups[groupIter->second].vector.fields.push_back(field);
  }

  for (auto& group : groups) {
    if (!group.isComponents) {
      continue;
    }
    auto& fields = group.vector.fields;
    auto orderedFields = std::vector<Field>(fields.size());
    for (const auto& field : fields) {
      auto index = std::size_t{};
      field.metadata().get("vector_component.index", index);
      ATLAS_ASSERT(index < orderedFields.size() && !orderedFields[index],
                   "Vector component indices must be unique and run from 0 "
                   "to (number of components - 1).");
      orderedFields[index] = field;
    }
    fields = std::move(orderedFields);
  }
  return groups;
}

// Pairs source and target groups positionally. A vector source may be paired
// with packed or component targets in either combination; a single target
// field paired with a vector source is treated as packed.
template <typename SourceGroups, typename TargetGroups, typename VectorFunctor,
          typename ScalarFunctor>
void forEachGroupPair(SourceGroups& sourceGroups, TargetGroups& targetGroups,
                      const VectorFunctor& vectorFunctor,
                      const ScalarFunctor& scalarFunctor) {
  ATLAS_ASSERT(sourceGroups.size() == targetGroups.size(),
               "Source and target field sets must contain the same fields, "
               "counting each vector as one field.");
  for (std::size_t i = 0; i < sourceGroups.size(); ++i) {
    auto& sourceGroup = sourceGroups[i];
    auto& targetGroup = targetGroups[i];
    const auto sourceIsVector =
        sourceGroup.isComponents || sourceGroup.vector.packed;
    if (!sourceIsVector) {
      ATLAS_ASSERT(!targetGroup.isComponents,
                   "Vector component target fields require vector source "
                   "fields.");
      scalarFunctor(sourceGroup.vector.fields.front(),
                    targetGroup.vector.fields.front());
      continue;
    }
    if (!targetGroup.isComponents) {
      targetGroup.vector.packed = true;
    }
    vectorFunctor(sourceGroup.vector, targetGroup.vector);
  }
}

std::size_t componentCount(const VectorFields& vectorFields) {
  return vectorFields.packed
             ? static_cast<std::size_t>(vectorFields.fields.front().variables())
             : vectorFields.fields.size();
}

// Shape of each component: (horizontal[, level]).
std::vector<idx_t> componentShape(const VectorFields& vectorFields) {
  const auto& firstField = vectorFields.fields.front();
  auto shape = std::vector<idx_t>(firstField.shape().begin(),
                                  firstField.shape().end());
  if (vectorFields.packed) {
    ATLAS_ASSERT(vectorFields.fields.size() == 1);
    ATLAS_ASSERT(shape.size() >= 2 && shape.back() == firstField.variables(),
                 "Packed vector fields must have the vector dimension last.");
    shape.pop_back();
  } else {
    for (const auto& field : vectorFields.fields) {
      ATLAS_ASSERT(field.shape() == firstField.shape(),
                   "Vector components must have identical shapes.");
    }
  }
  return shape;
}

// Checks source and target describe compatible vectors for a matrix with
// nRows rows (target points) and nCols columns (source points).
void checkVectorFields(const VectorFields& sourceFields,
                       const VectorFields& targetFields, Index nRows,
                       Index nCols) {
  const auto nComponents = componentCount(sourceFields);
  ATLAS_ASSERT(nComponents == componentCount(targetFields),
               "Source and target vectors have different numbers of "
               "components.");
  ATLAS_ASSERT(nComponents == 2 || nComponents == 3,
               "Vector fields must have 2 or 3 components.");

  const auto datatype = sourceFields.fields.front().datatype();
  for (const auto* vectorFields : {&sourceFields, &targetFields}) {
    for (const auto& field : vectorFields->fields) {
      ATLAS_ASSERT(field.datatype() == datatype,
                   "Source and target vector fields must have the same "
                   "data type.");
    }
  }

  const auto sourceShape = componentShape(sourceFields);
  const auto targetShape = componentShape(targetFields);
  ATLAS_ASSERT(sourceShape.size() == targetShape.size());
  for (std::size_t dim = 1; dim < sourceShape.size(); ++dim) {
    ATLAS_ASSERT(sourceShape[dim] == targetShape[dim],
                 "Source and target vectors must have the same "
                 "non-horizontal shape.");
  }
  ATLAS_ASSERT(targetShape.front() >= nRows);
  ATLAS_ASSERT(sourceShape.front() >= nCols);
}

// Returns, for each of the first nPoints points of functionSpace, -1 if the
// function space's halo exchange of "vector" fields negates the horizontal
// components there, otherwise +1. Returns an empty vector if no point is
// negated. This mirrors FixupHaloForVectors in StructuredColumns.cc: halo
// rows beyond either pole have their local frame reversed.
std::vector<Real> poleHaloSigns(const FunctionSpace& functionSpace,
                                Index nPoints) {
  auto signs = std::vector<Real>{};
  const auto structuredColumns = functionspace::StructuredColumns(functionSpace);
  if (!structuredColumns) {
    return signs;
  }
  const auto ny = structuredColumns.grid().ny();
  for (auto j = structuredColumns.j_begin_halo();
       j < structuredColumns.j_end_halo(); ++j) {
    if (j >= 0 && j < ny) {
      continue;
    }
    for (auto i = structuredColumns.i_begin_halo(j);
         i < structuredColumns.i_end_halo(j); ++i) {
      const auto index = structuredColumns.index(i, j);
      if (index < nPoints) {
        if (signs.empty()) {
          signs.assign(nPoints, Real{1});
        }
        signs[index] = Real{-1};
      }
    }
  }
  return signs;
}

template <typename ViewMaker, std::size_t... ComponentIndices>
auto makeViewArray(const ViewMaker& makeView,
                   std::index_sequence<ComponentIndices...>) {
  return std::array{makeView(ComponentIndices)...};
}

template <std::size_t NComponents, typename MatMul, typename SourceViewMaker,
          typename TargetViewMaker>
void applyMatMul(const MatMul& matMul, const SourceViewMaker& makeSourceView,
                 const TargetViewMaker& makeTargetView) {
  constexpr auto componentIndices = std::make_index_sequence<NComponents>{};
  const auto sourceViews = makeViewArray(makeSourceView, componentIndices);
  auto targetViews = makeViewArray(makeTargetView, componentIndices);
  matMul.apply(sourceViews, targetViews);
}

// Returns a strided view of one component of a packed (rank 2 or 3) vector
// field view.
template <typename View>
auto sliceComponent(View& view, std::size_t component) {
  const auto index = static_cast<idx_t>(component);
  if constexpr (std::decay_t<View>::rank() == 2) {
    return view.slice(array::Range::all(), index);
  } else {
    return view.slice(array::Range::all(), array::Range::all(), index);
  }
}

// Calls function(makeView), where makeView(c) returns a view of component c
// with element type ViewValue and rank ComponentRank, sliced from a packed
// field or made from a component field.
template <typename ViewValue, int ComponentRank, typename Fields,
          typename Function>
void withComponentViews(Fields& vectorFields, const Function& function) {
  if (vectorFields.packed) {
    auto packedView = array::make_view<ViewValue, ComponentRank + 1>(
        vectorFields.fields.front());
    function([&](std::size_t component) {
      return sliceComponent(packedView, component);
    });
  } else {
    function([&](std::size_t component) {
      return array::make_view<ViewValue, ComponentRank>(
          vectorFields.fields[component]);
    });
  }
}

template <typename Value, int ComponentRank, typename MatMul>
void applyVectorMatMul(const VectorFields& sourceFields,
                       VectorFields& targetFields, const MatMul& matMul) {
  withComponentViews<const Value, ComponentRank>(
      sourceFields, [&](const auto& makeSourceView) {
        withComponentViews<Value, ComponentRank>(
            targetFields, [&](const auto& makeTargetView) {
              if (componentCount(sourceFields) == 2) {
                applyMatMul<2>(matMul, makeSourceView, makeTargetView);
              } else {
                applyMatMul<3>(matMul, makeSourceView, makeTargetView);
              }
            });
      });
}

template <typename Value, typename MatMul>
void applyVectorMatMul(const VectorFields& sourceFields,
                       VectorFields& targetFields, const MatMul& matMul) {
  switch (componentShape(sourceFields).size()) {
    case 1:
      return applyVectorMatMul<Value, 1>(sourceFields, targetFields, matMul);
    case 2:
      return applyVectorMatMul<Value, 2>(sourceFields, targetFields, matMul);
    default:
      ATLAS_THROW_EXCEPTION(
          "Error: vector components must have rank 1 or 2 (rank 2 or 3 for "
          "packed vector fields).");
  }
}

}  // namespace


using namespace detail;

using WeightsMatMul = detail::ComplexMatrixMultiply<true>;
using WeightsMatMulAdjoint = detail::ComplexMatrixMultiply<false>;

SphericalVector::SphericalVector(const Config& config) : Method(config) {
  const auto* conf = dynamic_cast<const eckit::LocalConfiguration*>(&config);
  ATLAS_ASSERT(conf, "config must be derived from eckit::LocalConfiguration");
  interpolationScheme_ = conf->getSubConfiguration("scheme");
  adjoint_ = conf->getBool("adjoint", false);
}

void SphericalVector::do_setup(const Grid& source, const Grid& target,
                               const Cache&) {
  ATLAS_NOTIMPLEMENTED;
}

void SphericalVector::do_setup(const FunctionSpace& source, const FunctionSpace& target,
                               const Cache&) {
  ATLAS_NOTIMPLEMENTED;
}

void SphericalVector::do_setup(const FunctionSpace& source,
                               const FunctionSpace& target) {
  ATLAS_TRACE("interpolation::method::SphericalVector::do_setup");
  source_ = source;
  target_ = target;

  if (target_.size() == 0) {
    return;
  }

  interpolationScheme_.set("adjoint", false); // The temporary interpolation object should not compute the adjoint
  auto matrix_cache = MatrixCache(Interpolation(interpolationScheme_, source_, target_));
  setMatrix(matrix_cache);
  if (adjoint_) {
    adjoint_matrix();
  }

  // Get matrix data.
  const auto m = atlas::linalg::make_host_view<eckit::linalg::Scalar>(matrix());
  const auto nRows = static_cast<Index>(m.rows());
  const auto nCols = static_cast<Index>(m.cols());
  const auto nNonZeros = static_cast<std::size_t>(m.nnz());
  const auto* outerIndices = m.outer();
  const auto* innerIndices = m.inner();
  const auto* baseWeights  = m.value();

  // Note: need to store copy of weights as Eigen3 sorts compressed rows by j
  // whereas eckit does not.
  auto complexTriplets = ComplexTriplets(nNonZeros);
  auto realTriplets = RealTriplets(nNonZeros);

  const auto sourceLonLatsView = array::make_view<double, 2>(source_.lonlat());
  const auto targetLonLatsView = array::make_view<double, 2>(target_.lonlat());
  const auto unitSphere = geometry::UnitSphere{};

  atlas_omp_parallel_for(auto rowIndex = Index{0}; rowIndex < nRows;
                         ++rowIndex) {
    for (auto dataIndex = outerIndices[rowIndex];
         dataIndex < outerIndices[rowIndex + 1]; ++dataIndex) {
      const auto colIndex = static_cast<Index>(innerIndices[dataIndex]);
      const auto baseWeight = baseWeights[dataIndex];

      const auto sourceLonLat = PointLonLat(sourceLonLatsView(colIndex, 0),
                                            sourceLonLatsView(colIndex, 1));
      const auto targetLonLat = PointLonLat(targetLonLatsView(rowIndex, 0),
                                            targetLonLatsView(rowIndex, 1));

      const auto alpha =
          unitSphere.greatCircleCourse(sourceLonLat, targetLonLat);

      const auto deltaAlpha =
          (alpha.first - alpha.second) * util::Constants::degreesToRadians();

      complexTriplets[dataIndex] = ComplexTriplet{
          rowIndex, colIndex,
          baseWeight * Complex{std::cos(deltaAlpha), std::sin(deltaAlpha)}};
      realTriplets[dataIndex] = RealTriplet{rowIndex, colIndex, baseWeight};
    }
  }

  complexWeights_ = ComplexMatrix(nRows, nCols, complexTriplets);
  realWeights_ = RealMatrix(nRows, nCols, realTriplets);
  sourcePoleHaloSigns_ = poleHaloSigns(source_, nCols);

  if (adjoint_) {
    complexWeightsAdjoint_ = complexWeights_.adjoint();
    realWeightsAdjoint_ = realWeights_.adjoint();
    adjointNonEmptyRows_ =
        WeightsMatMulAdjoint::nonEmptyRows(complexWeightsAdjoint_);
  }
}

void SphericalVector::print(std::ostream&) const { ATLAS_NOTIMPLEMENTED; }

void SphericalVector::do_execute(const FieldSet& sourceFieldSet,
                                 FieldSet& targetFieldSet,
                                 Metadata& metadata) const {
  ATLAS_TRACE("atlas::interpolation::method::SphericalVector::do_execute()");

  const auto sourceGroups = groupFields(sourceFieldSet);
  auto targetGroups = groupFields(targetFieldSet);
  forEachGroupPair(
      sourceGroups, targetGroups,
      [&](const VectorFields& sourceFields, VectorFields& targetFields) {
        execute_vector(sourceFields, targetFields);
      },
      [&](const Field& sourceField, Field& targetField) {
        do_execute(sourceField, targetField, metadata);
      });
}

void SphericalVector::do_execute(const Field& sourceField, Field& targetField,
                                 Metadata&) const {
  ATLAS_TRACE("atlas::interpolation::method::SphericalVector::do_execute()");

  if (!isPackedVector(sourceField)) {
    auto metadata = Metadata();
    Method::do_execute(sourceField, targetField, metadata);
    return;
  }

  const auto sourceFields = VectorFields{{sourceField}, true};
  auto targetFields = VectorFields{{targetField}, true};
  execute_vector(sourceFields, targetFields);
}

void SphericalVector::do_execute_adjoint(FieldSet& sourceFieldSet,
                                         const FieldSet& targetFieldSet,
                                         Metadata& metadata) const {
  ATLAS_TRACE(
      "atlas::interpolation::method::SphericalVector::do_execute_adjoint()");

  auto sourceGroups = groupFields(sourceFieldSet);
  auto targetGroups = groupFields(targetFieldSet);
  forEachGroupPair(
      sourceGroups, targetGroups,
      [&](VectorFields& sourceFields, const VectorFields& targetFields) {
        execute_adjoint_vector(sourceFields, targetFields);
      },
      [&](Field& sourceField, const Field& targetField) {
        do_execute_adjoint(sourceField, targetField, metadata);
      });
}

void SphericalVector::do_execute_adjoint(Field& sourceField,
                                         const Field& targetField,
                                         Metadata&) const {
  ATLAS_TRACE(
      "atlas::interpolation::method::SphericalVector::do_execute_adjoint()");

  if (!isPackedVector(sourceField)) {
    auto metadata = Metadata();
    Method::do_execute_adjoint(sourceField, targetField, metadata);
    return;
  }

  auto sourceFields = VectorFields{{sourceField}, true};
  const auto targetFields = VectorFields{{targetField}, true};
  execute_adjoint_vector(sourceFields, targetFields);
}

const std::vector<Real>* SphericalVector::component_source_signs(
    const VectorFields& sourceFields) const {
  // Packed fields receive the pole-halo sign change from the function space's
  // vector halo exchange. Component fields are exchanged as scalars, so the
  // sign change is applied to the weights instead.
  return sourceFields.packed || sourcePoleHaloSigns_.empty()
             ? nullptr
             : &sourcePoleHaloSigns_;
}

void SphericalVector::execute_vector(const VectorFields& sourceFields,
                                     VectorFields& targetFields) const {
  ATLAS_TRACE(
      "atlas::interpolation::method::SphericalVector::execute_vector()");

  for (const auto& sourceField : sourceFields.fields) {
    haloExchange(sourceField);
  }

  if (complexWeights_.nonZeros() > 0) {
    checkVectorFields(sourceFields, targetFields, complexWeights_.rows(),
                      complexWeights_.cols());
    interpolate_vector(sourceFields, targetFields,
                       WeightsMatMul(complexWeights_, realWeights_,
                                     component_source_signs(sourceFields)));
  }
  for (auto& targetField : targetFields.fields) {
    targetField.set_dirty();
  }
}

void SphericalVector::execute_adjoint_vector(
    VectorFields& sourceFields, const VectorFields& targetFields) const {
  ATLAS_TRACE(
      "atlas::interpolation::method::SphericalVector::"
      "execute_adjoint_vector()");

  ATLAS_ASSERT(adjoint_, "\"adjoint\" needs to be set to \"true\" in Config.");
  if (complexWeightsAdjoint_.nonZeros() > 0) {
    checkVectorFields(sourceFields, targetFields,
                      complexWeightsAdjoint_.cols(),
                      complexWeightsAdjoint_.rows());
    interpolate_vector(
        targetFields, sourceFields,
        WeightsMatMulAdjoint(complexWeightsAdjoint_, realWeightsAdjoint_,
                             adjointNonEmptyRows_, nullptr,
                             component_source_signs(sourceFields)));
  }
  for (auto& sourceField : sourceFields.fields) {
    sourceField.set_dirty();
    adjointHaloExchange(sourceField);
  }
}

template <typename MatMul>
void SphericalVector::interpolate_vector(const VectorFields& sourceFields,
                                         VectorFields& targetFields,
                                         const MatMul& matMul) {
  const auto datatype = sourceFields.fields.front().datatype();
  if (datatype == array::DataType::kind<double>()) {
    applyVectorMatMul<double>(sourceFields, targetFields, matMul);
  } else if (datatype == array::DataType::kind<float>()) {
    applyVectorMatMul<float>(sourceFields, targetFields, matMul);
  } else {
    ATLAS_THROW_EXCEPTION("Error: no support for value type = " +
                          datatype.str() +
                          ". Vector fields must have value type float or "
                          "double.");
  }
}

}  // namespace method
}  // namespace interpolation
}  // namespace atlas
