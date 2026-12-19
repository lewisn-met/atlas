/*
 * (C) Crown Copyright 2024 Met Office
 *
 * This software is licensed under the terms of the Apache Licence Version 2.0
 * which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
 */

#pragma once

#include <vector>

#include "atlas/field/Field.h"
#include "atlas/functionspace/FunctionSpace.h"
#include "atlas/interpolation/method/Method.h"
#include "atlas/interpolation/method/sphericalvector/Types.h"

namespace atlas {
namespace interpolation {
namespace method {

namespace detail {

/// @brief A vector field, supplied either as a single packed field (with
///        "type" metadata "vector") or as separate component fields (with
///        "vector_component" metadata), ordered by component index.
struct VectorFields {
  std::vector<Field> fields{};
  bool packed{false};
};

}  // namespace detail

class SphericalVector : public Method {
 public:
  /// @brief   Interpolation post-processor for vector field interpolation
  ///
  /// @details Takes a base interpolation config keyed to "scheme" and creates
  ///          A set of complex intepolation weights which rotate source vector
  ///          elements into the target elements' individual frame of reference.
  ///          Method works by creating a great-circle arc between the source
  ///          and target locations; the amount of rotation is determined by the
  ///          difference the in the great-cricle course (relative to north) at
  ///          the source and target location.
  ///          Both source and target fields require the "type" metadata to be
  ///          set to "vector" for this method to be invoked. Otherwise, the
  ///          base scalar interpolation method is invoked.
  ///          Note: This method only works with matrix-based interpolation
  ///          schemes.
  ///
  SphericalVector(const Config& config);
  ~SphericalVector() override {}

  void print(std::ostream&) const override;
  const FunctionSpace& source() const override { return source_; }
  const FunctionSpace& target() const override { return target_; }

  void do_execute(const FieldSet& sourceFieldSet, FieldSet& targetFieldSet,
                  Metadata& metadata) const override;
  void do_execute(const Field& sourceField, Field& targetField,
                  Metadata& metadata) const override;

  void do_execute_adjoint(FieldSet& sourceFieldSet,
                          const FieldSet& targetFieldSet,
                          Metadata& metadata) const override;
  void do_execute_adjoint(Field& sourceField, const Field& targetField,
                          Metadata& metadata) const override;

 private:
  template <typename MatMul>
  static void interpolate_vector(const detail::VectorFields& sourceFields,
                                 detail::VectorFields& targetFields,
                                 const MatMul& matMul);

  void execute_vector(const detail::VectorFields& sourceFields,
                      detail::VectorFields& targetFields) const;
  void execute_adjoint_vector(detail::VectorFields& sourceFields,
                              const detail::VectorFields& targetFields) const;

  /// @brief Signs applied to the complex weights for component (scalar
  ///        halo-exchanged) source fields, or nullptr if none are needed.
  const std::vector<detail::Real>* component_source_signs(
      const detail::VectorFields& sourceFields) const;

  using Method::do_setup;
  void do_setup(const FunctionSpace& source,
                const FunctionSpace& target) override;
  void do_setup(const Grid& source, const Grid& target, const Cache&) override;
  void do_setup(const FunctionSpace& source, const FunctionSpace& target, const Cache&) override;

  eckit::LocalConfiguration interpolationScheme_{};

  FunctionSpace source_{};
  FunctionSpace target_{};

  detail::ComplexMatrix complexWeights_{};
  detail::RealMatrix realWeights_{};
  detail::ComplexMatrix complexWeightsAdjoint_{};
  detail::RealMatrix realWeightsAdjoint_{};
  std::vector<detail::Index> adjointNonEmptyRows_{};
  std::vector<detail::Real> sourcePoleHaloSigns_{};
  bool adjoint_;
};

}  // namespace method
}  // namespace interpolation
}  // namespace atlas
