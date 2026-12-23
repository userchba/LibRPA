#pragma once

#include <complex>
#include <map>

#include "matrix_m.h"
#include "vector3_order.h"

namespace librpa_int
{

// Dense blocks with independent lattice-translation supports. Storage order,
// physical units and Fourier-completion conventions belong to the caller.
using LocalizedMatrix = std::map<Vector3_Order<int>, Matz>;

namespace localized_operator
{
//! exp(+i 2 pi k.R) with fractional k.
inline cplxdb phase(const Vector3_Order<double>& k, const Vector3_Order<int>& r)
{
    constexpr double two_pi = 6.283185307179586476925286766559;
    return std::polar(1.0, two_pi * (k.x * r.x + k.y * r.y + k.z * r.z));
}
}  // namespace localized_operator

}  // namespace librpa_int
