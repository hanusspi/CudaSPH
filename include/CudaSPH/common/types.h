#pragma once

#include <cstdint>
#include <cmath>
#include <limits>

// CUDA compatibility macros
#ifdef __CUDACC__
#define CUDA_CALLABLE __host__ __device__
#define CUDA_DEVICE __device__
#define CUDA_HOST __host__
#else
#define CUDA_CALLABLE
#define CUDA_DEVICE
#define CUDA_HOST
#endif

namespace cudasph {

// Forward declarations
template<typename T> struct Vec3;

// 3D Vector template
template<typename T>
struct Vec3 {
    T x, y, z;

    CUDA_CALLABLE Vec3() : x(T(0)), y(T(0)), z(T(0)) {}
    CUDA_CALLABLE Vec3(T val) : x(val), y(val), z(val) {}
    CUDA_CALLABLE Vec3(T x_, T y_, T z_) : x(x_), y(y_), z(z_) {}

    // Array-style access
    CUDA_CALLABLE T& operator[](int i) {
        return (&x)[i];
    }
    CUDA_CALLABLE const T& operator[](int i) const {
        return (&x)[i];
    }

    // Arithmetic operations
    CUDA_CALLABLE Vec3 operator+(const Vec3& v) const {
        return Vec3(x + v.x, y + v.y, z + v.z);
    }
    CUDA_CALLABLE Vec3 operator-(const Vec3& v) const {
        return Vec3(x - v.x, y - v.y, z - v.z);
    }
    CUDA_CALLABLE Vec3 operator*(T s) const {
        return Vec3(x * s, y * s, z * s);
    }
    CUDA_CALLABLE Vec3 operator/(T s) const {
        return Vec3(x / s, y / s, z / s);
    }
    CUDA_CALLABLE Vec3 operator*(const Vec3& v) const {
        return Vec3(x * v.x, y * v.y, z * v.z);
    }
    CUDA_CALLABLE Vec3 operator/(const Vec3& v) const {
        return Vec3(x / v.x, y / v.y, z / v.z);
    }

    // Compound assignment
    CUDA_CALLABLE Vec3& operator+=(const Vec3& v) {
        x += v.x; y += v.y; z += v.z;
        return *this;
    }
    CUDA_CALLABLE Vec3& operator-=(const Vec3& v) {
        x -= v.x; y -= v.y; z -= v.z;
        return *this;
    }
    CUDA_CALLABLE Vec3& operator*=(T s) {
        x *= s; y *= s; z *= s;
        return *this;
    }
    CUDA_CALLABLE Vec3& operator/=(T s) {
        x /= s; y /= s; z /= s;
        return *this;
    }

    // Unary minus
    CUDA_CALLABLE Vec3 operator-() const {
        return Vec3(-x, -y, -z);
    }

    // Dot product
    CUDA_CALLABLE T dot(const Vec3& v) const {
        return x * v.x + y * v.y + z * v.z;
    }

    // Cross product
    CUDA_CALLABLE Vec3 cross(const Vec3& v) const {
        return Vec3(
            y * v.z - z * v.y,
            z * v.x - x * v.z,
            x * v.y - y * v.x
        );
    }

    // Length and normalization
    CUDA_CALLABLE T length_squared() const {
        return x * x + y * y + z * z;
    }
    CUDA_CALLABLE T length() const {
        return std::sqrt(length_squared());
    }
    CUDA_CALLABLE Vec3 normalized() const {
        T len = length();
        if (len > T(0)) {
            return *this / len;
        }
        return *this;
    }

    // Component-wise min/max
    CUDA_CALLABLE static Vec3 min(const Vec3& a, const Vec3& b) {
        return Vec3(
            a.x < b.x ? a.x : b.x,
            a.y < b.y ? a.y : b.y,
            a.z < b.z ? a.z : b.z
        );
    }
    CUDA_CALLABLE static Vec3 max(const Vec3& a, const Vec3& b) {
        return Vec3(
            a.x > b.x ? a.x : b.x,
            a.y > b.y ? a.y : b.y,
            a.z > b.z ? a.z : b.z
        );
    }

    // Floor operation
    CUDA_CALLABLE Vec3 floor() const {
        return Vec3(std::floor(x), std::floor(y), std::floor(z));
    }
};

// Scalar * Vec3
template<typename T>
CUDA_CALLABLE Vec3<T> operator*(T s, const Vec3<T>& v) {
    return v * s;
}

// Type aliases
using Vec3d = Vec3<double>;
using Vec3f = Vec3<float>;
using Vec3i = Vec3<int>;
using Vec3u = Vec3<uint32_t>;

// Axis-Aligned Bounding Box
template<typename T>
struct AABB {
    Vec3<T> min_corner;
    Vec3<T> max_corner;

    CUDA_CALLABLE AABB()
        : min_corner(std::numeric_limits<T>::max())
        , max_corner(std::numeric_limits<T>::lowest()) {}

    CUDA_CALLABLE AABB(const Vec3<T>& min_, const Vec3<T>& max_)
        : min_corner(min_), max_corner(max_) {}

    CUDA_CALLABLE Vec3<T> diagonal() const {
        return max_corner - min_corner;
    }

    CUDA_CALLABLE Vec3<T> center() const {
        return (min_corner + max_corner) * T(0.5);
    }

    CUDA_CALLABLE bool contains(const Vec3<T>& p) const {
        return p.x >= min_corner.x && p.x <= max_corner.x &&
               p.y >= min_corner.y && p.y <= max_corner.y &&
               p.z >= min_corner.z && p.z <= max_corner.z;
    }

    CUDA_CALLABLE void extend(const Vec3<T>& p) {
        min_corner = Vec3<T>::min(min_corner, p);
        max_corner = Vec3<T>::max(max_corner, p);
    }

    CUDA_CALLABLE void extend(const AABB& other) {
        min_corner = Vec3<T>::min(min_corner, other.min_corner);
        max_corner = Vec3<T>::max(max_corner, other.max_corner);
    }

    CUDA_CALLABLE T volume() const {
        Vec3<T> d = diagonal();
        return d.x * d.y * d.z;
    }
};

using AABBd = AABB<double>;
using AABBf = AABB<float>;

// Constants
constexpr uint32_t INVALID_CELL = std::numeric_limits<uint32_t>::max();

} // namespace cudasph
