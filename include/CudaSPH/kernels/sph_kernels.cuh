#pragma once

#include <CudaSPH/common/types.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

namespace cudasph {

// Cubic Spline SPH Kernel
// This is the same kernel used by Discregrid for density map generation
struct CubicKernel {
    double radius;
    double k;      // Normalization constant for W
    double l;      // Normalization constant for gradW
    double W_zero; // W(0)

    CUDA_CALLABLE CubicKernel() : radius(1.0), k(0.0), l(0.0), W_zero(0.0) {}

    CUDA_CALLABLE void setRadius(double h) {
        radius = h;
        double h3 = h * h * h;
        k = 8.0 / (M_PI * h3);
        l = 48.0 / (M_PI * h3);
        W_zero = k; // W(0) = k * 1.0
    }

    CUDA_CALLABLE double getRadius() const { return radius; }

    // Kernel value W(|r|)
    CUDA_CALLABLE double W(const Vec3d& r) const {
        double rl = r.length();
        double q = rl / radius;

        if (q > 1.0) {
            return 0.0;
        }

        if (q <= 0.5) {
            double q2 = q * q;
            double q3 = q2 * q;
            return k * (6.0 * q3 - 6.0 * q2 + 1.0);
        } else {
            double _1mq = 1.0 - q;
            return k * (2.0 * _1mq * _1mq * _1mq);
        }
    }

    // Kernel value from scalar distance
    CUDA_CALLABLE double W(double rl) const {
        double q = rl / radius;

        if (q > 1.0) {
            return 0.0;
        }

        if (q <= 0.5) {
            double q2 = q * q;
            double q3 = q2 * q;
            return k * (6.0 * q3 - 6.0 * q2 + 1.0);
        } else {
            double _1mq = 1.0 - q;
            return k * (2.0 * _1mq * _1mq * _1mq);
        }
    }

    // Kernel gradient gradW(r)
    CUDA_CALLABLE Vec3d gradW(const Vec3d& r) const {
        double rl = r.length();
        double q = rl / radius;

        if (q > 1.0 || rl < 1.0e-10) {
            return Vec3d(0.0);
        }

        Vec3d gradq = r * (1.0 / (rl * radius));

        if (q <= 0.5) {
            return gradq * (l * q * (3.0 * q - 2.0));
        } else {
            double factor = 1.0 - q;
            return gradq * (l * (-factor * factor));
        }
    }

    CUDA_CALLABLE double getWZero() const { return W_zero; }
};

// Wendland C2 kernel (alternative)
struct WendlandC2Kernel {
    double radius;
    double k;
    double l;

    CUDA_CALLABLE WendlandC2Kernel() : radius(1.0), k(0.0), l(0.0) {}

    CUDA_CALLABLE void setRadius(double h) {
        radius = h;
        double h3 = h * h * h;
        k = 21.0 / (2.0 * M_PI * h3);
        l = k;
    }

    CUDA_CALLABLE double getRadius() const { return radius; }

    CUDA_CALLABLE double W(const Vec3d& r) const {
        double rl = r.length();
        double q = rl / radius;

        if (q > 1.0) {
            return 0.0;
        }

        double _1mq = 1.0 - q;
        double _1mq2 = _1mq * _1mq;
        double _1mq4 = _1mq2 * _1mq2;
        return k * _1mq4 * (4.0 * q + 1.0);
    }

    CUDA_CALLABLE Vec3d gradW(const Vec3d& r) const {
        double rl = r.length();
        double q = rl / radius;

        if (q > 1.0 || rl < 1.0e-10) {
            return Vec3d(0.0);
        }

        double _1mq = 1.0 - q;
        double _1mq3 = _1mq * _1mq * _1mq;

        // Derivative: -20 * q * (1-q)^3 / h
        Vec3d gradq = r * (1.0 / (rl * radius));
        return gradq * (l * (-20.0 * q * _1mq3));
    }
};

} // namespace cudasph
