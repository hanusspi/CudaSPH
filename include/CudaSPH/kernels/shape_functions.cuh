#pragma once

#include <CudaSPH/common/types.h>

namespace cudasph {

// Abscissae for 32-node cubic Lagrange element (reordered as in Discregrid shape_function_)
// These define the reference coordinates for each node in [-1,1]^3
CUDA_DEVICE constexpr float ABSCISSAE[32][3] = {
    {-1.0f, -1.0f, -1.0f}, // 0
    { 1.0f, -1.0f, -1.0f}, // 1
    {-1.0f,  1.0f, -1.0f}, // 2
    { 1.0f,  1.0f, -1.0f}, // 3
    {-1.0f, -1.0f,  1.0f}, // 4
    { 1.0f, -1.0f,  1.0f}, // 5
    {-1.0f,  1.0f,  1.0f}, // 6
    { 1.0f,  1.0f,  1.0f}, // 7

    {-1.0f/3.0f, -1.0f, -1.0f}, // 8
    { 1.0f/3.0f, -1.0f, -1.0f}, // 9
    {-1.0f/3.0f, -1.0f,  1.0f}, // 10
    { 1.0f/3.0f, -1.0f,  1.0f}, // 11
    {-1.0f/3.0f,  1.0f, -1.0f}, // 12
    { 1.0f/3.0f,  1.0f, -1.0f}, // 13
    {-1.0f/3.0f,  1.0f,  1.0f}, // 14
    { 1.0f/3.0f,  1.0f,  1.0f}, // 15

    {-1.0f, -1.0f/3.0f, -1.0f}, // 16
    {-1.0f,  1.0f/3.0f, -1.0f}, // 17
    { 1.0f, -1.0f/3.0f, -1.0f}, // 18
    { 1.0f,  1.0f/3.0f, -1.0f}, // 19
    {-1.0f, -1.0f/3.0f,  1.0f}, // 20
    {-1.0f,  1.0f/3.0f,  1.0f}, // 21
    { 1.0f, -1.0f/3.0f,  1.0f}, // 22
    { 1.0f,  1.0f/3.0f,  1.0f}, // 23

    {-1.0f, -1.0f, -1.0f/3.0f}, // 24
    {-1.0f, -1.0f,  1.0f/3.0f}, // 25
    {-1.0f,  1.0f, -1.0f/3.0f}, // 26
    {-1.0f,  1.0f,  1.0f/3.0f}, // 27
    { 1.0f, -1.0f, -1.0f/3.0f}, // 28
    { 1.0f, -1.0f,  1.0f/3.0f}, // 29
    { 1.0f,  1.0f, -1.0f/3.0f}, // 30
    { 1.0f,  1.0f,  1.0f/3.0f}  // 31
};

// Shape function values (32 values)
struct ShapeFunctionValues {
    float N[32];
};

// Shape function gradients (32 x 3 = 96 values)
struct ShapeFunctionGradients {
    float dN[32][3];
};

// Compute 32 cubic Lagrange shape functions at reference coordinate xi in [-1,1]^3
// This is a direct port of Discregrid's shape_function_() from cubic_lagrange_discrete_grid.cpp
CUDA_CALLABLE inline void computeShapeFunctions(
    const Vec3f& xi,
    ShapeFunctionValues& N,
    ShapeFunctionGradients* dN = nullptr)
{
    float x = xi.x;
    float y = xi.y;
    float z = xi.z;

    float x2 = x * x;
    float y2 = y * y;
    float z2 = z * z;

    float _1mx = 1.0f - x;
    float _1my = 1.0f - y;
    float _1mz = 1.0f - z;

    float _1px = 1.0f + x;
    float _1py = 1.0f + y;
    float _1pz = 1.0f + z;

    float _1m3x = 1.0f - 3.0f * x;
    float _1m3y = 1.0f - 3.0f * y;
    float _1m3z = 1.0f - 3.0f * z;

    float _1p3x = 1.0f + 3.0f * x;
    float _1p3y = 1.0f + 3.0f * y;
    float _1p3z = 1.0f + 3.0f * z;

    float _1mxt1my = _1mx * _1my;
    float _1mxt1py = _1mx * _1py;
    float _1pxt1my = _1px * _1my;
    float _1pxt1py = _1px * _1py;

    float _1mxt1mz = _1mx * _1mz;
    float _1mxt1pz = _1mx * _1pz;
    float _1pxt1mz = _1px * _1mz;
    float _1pxt1pz = _1px * _1pz;

    float _1myt1mz = _1my * _1mz;
    float _1myt1pz = _1my * _1pz;
    float _1pyt1mz = _1py * _1mz;
    float _1pyt1pz = _1py * _1pz;

    float _1mx2 = 1.0f - x2;
    float _1my2 = 1.0f - y2;
    float _1mz2 = 1.0f - z2;

    // Corner nodes (0-7)
    float fac = 1.0f / 64.0f * (9.0f * (x2 + y2 + z2) - 19.0f);
    N.N[0] = fac * _1mxt1my * _1mz;
    N.N[1] = fac * _1pxt1my * _1mz;
    N.N[2] = fac * _1mxt1py * _1mz;
    N.N[3] = fac * _1pxt1py * _1mz;
    N.N[4] = fac * _1mxt1my * _1pz;
    N.N[5] = fac * _1pxt1my * _1pz;
    N.N[6] = fac * _1mxt1py * _1pz;
    N.N[7] = fac * _1pxt1py * _1pz;

    // Edge nodes along X (8-15)
    fac = 9.0f / 64.0f * _1mx2;
    float fact1m3x = fac * _1m3x;
    float fact1p3x = fac * _1p3x;
    N.N[8]  = fact1m3x * _1myt1mz;
    N.N[9]  = fact1p3x * _1myt1mz;
    N.N[10] = fact1m3x * _1myt1pz;
    N.N[11] = fact1p3x * _1myt1pz;
    N.N[12] = fact1m3x * _1pyt1mz;
    N.N[13] = fact1p3x * _1pyt1mz;
    N.N[14] = fact1m3x * _1pyt1pz;
    N.N[15] = fact1p3x * _1pyt1pz;

    // Edge nodes along Y (16-23)
    fac = 9.0f / 64.0f * _1my2;
    float fact1m3y = fac * _1m3y;
    float fact1p3y = fac * _1p3y;
    N.N[16] = fact1m3y * _1mxt1mz;
    N.N[17] = fact1p3y * _1mxt1mz;
    N.N[18] = fact1m3y * _1pxt1mz;
    N.N[19] = fact1p3y * _1pxt1mz;
    N.N[20] = fact1m3y * _1mxt1pz;
    N.N[21] = fact1p3y * _1mxt1pz;
    N.N[22] = fact1m3y * _1pxt1pz;
    N.N[23] = fact1p3y * _1pxt1pz;

    // Edge nodes along Z (24-31)
    fac = 9.0f / 64.0f * _1mz2;
    float fact1m3z = fac * _1m3z;
    float fact1p3z = fac * _1p3z;
    N.N[24] = fact1m3z * _1mxt1my;
    N.N[25] = fact1p3z * _1mxt1my;
    N.N[26] = fact1m3z * _1mxt1py;
    N.N[27] = fact1p3z * _1mxt1py;
    N.N[28] = fact1m3z * _1pxt1my;
    N.N[29] = fact1p3z * _1pxt1my;
    N.N[30] = fact1m3z * _1pxt1py;
    N.N[31] = fact1p3z * _1pxt1py;

    // Compute gradients if requested
    if (dN != nullptr) {
        float _9t3x2py2pz2m19 = 9.0f * (3.0f * x2 + y2 + z2) - 19.0f;
        float _9tx2p3y2pz2m19 = 9.0f * (x2 + 3.0f * y2 + z2) - 19.0f;
        float _9tx2py2p3z2m19 = 9.0f * (x2 + y2 + 3.0f * z2) - 19.0f;
        float _18x = 18.0f * x;
        float _18y = 18.0f * y;
        float _18z = 18.0f * z;

        float _3m9x2 = 3.0f - 9.0f * x2;
        float _3m9y2 = 3.0f - 9.0f * y2;
        float _3m9z2 = 3.0f - 9.0f * z2;

        float _2x = 2.0f * x;
        float _2y = 2.0f * y;
        float _2z = 2.0f * z;

        float _18xm9t3x2py2pz2m19 = _18x - _9t3x2py2pz2m19;
        float _18xp9t3x2py2pz2m19 = _18x + _9t3x2py2pz2m19;
        float _18ym9tx2p3y2pz2m19 = _18y - _9tx2p3y2pz2m19;
        float _18yp9tx2p3y2pz2m19 = _18y + _9tx2p3y2pz2m19;
        float _18zm9tx2py2p3z2m19 = _18z - _9tx2py2p3z2m19;
        float _18zp9tx2py2p3z2m19 = _18z + _9tx2py2p3z2m19;

        // Corner nodes gradients (0-7)
        dN->dN[0][0] = _18xm9t3x2py2pz2m19 * _1myt1mz / 64.0f;
        dN->dN[0][1] = _1mxt1mz * _18ym9tx2p3y2pz2m19 / 64.0f;
        dN->dN[0][2] = _1mxt1my * _18zm9tx2py2p3z2m19 / 64.0f;

        dN->dN[1][0] = _18xp9t3x2py2pz2m19 * _1myt1mz / 64.0f;
        dN->dN[1][1] = _1pxt1mz * _18ym9tx2p3y2pz2m19 / 64.0f;
        dN->dN[1][2] = _1pxt1my * _18zm9tx2py2p3z2m19 / 64.0f;

        dN->dN[2][0] = _18xm9t3x2py2pz2m19 * _1pyt1mz / 64.0f;
        dN->dN[2][1] = _1mxt1mz * _18yp9tx2p3y2pz2m19 / 64.0f;
        dN->dN[2][2] = _1mxt1py * _18zm9tx2py2p3z2m19 / 64.0f;

        dN->dN[3][0] = _18xp9t3x2py2pz2m19 * _1pyt1mz / 64.0f;
        dN->dN[3][1] = _1pxt1mz * _18yp9tx2p3y2pz2m19 / 64.0f;
        dN->dN[3][2] = _1pxt1py * _18zm9tx2py2p3z2m19 / 64.0f;

        dN->dN[4][0] = _18xm9t3x2py2pz2m19 * _1myt1pz / 64.0f;
        dN->dN[4][1] = _1mxt1pz * _18ym9tx2p3y2pz2m19 / 64.0f;
        dN->dN[4][2] = _1mxt1my * _18zp9tx2py2p3z2m19 / 64.0f;

        dN->dN[5][0] = _18xp9t3x2py2pz2m19 * _1myt1pz / 64.0f;
        dN->dN[5][1] = _1pxt1pz * _18ym9tx2p3y2pz2m19 / 64.0f;
        dN->dN[5][2] = _1pxt1my * _18zp9tx2py2p3z2m19 / 64.0f;

        dN->dN[6][0] = _18xm9t3x2py2pz2m19 * _1pyt1pz / 64.0f;
        dN->dN[6][1] = _1mxt1pz * _18yp9tx2p3y2pz2m19 / 64.0f;
        dN->dN[6][2] = _1mxt1py * _18zp9tx2py2p3z2m19 / 64.0f;

        dN->dN[7][0] = _18xp9t3x2py2pz2m19 * _1pyt1pz / 64.0f;
        dN->dN[7][1] = _1pxt1pz * _18yp9tx2p3y2pz2m19 / 64.0f;
        dN->dN[7][2] = _1pxt1py * _18zp9tx2py2p3z2m19 / 64.0f;

        // Edge nodes along X gradients (8-15)
        float _m3m9x2m2x = -_3m9x2 - _2x;
        float _p3m9x2m2x = _3m9x2 - _2x;
        float _1mx2t1m3x = _1mx2 * _1m3x;
        float _1mx2t1p3x = _1mx2 * _1p3x;

        dN->dN[8][0]  = _m3m9x2m2x * _1myt1mz * 9.0f / 64.0f;
        dN->dN[8][1]  = -_1mx2t1m3x * _1mz * 9.0f / 64.0f;
        dN->dN[8][2]  = -_1mx2t1m3x * _1my * 9.0f / 64.0f;

        dN->dN[9][0]  = _p3m9x2m2x * _1myt1mz * 9.0f / 64.0f;
        dN->dN[9][1]  = -_1mx2t1p3x * _1mz * 9.0f / 64.0f;
        dN->dN[9][2]  = -_1mx2t1p3x * _1my * 9.0f / 64.0f;

        dN->dN[10][0] = _m3m9x2m2x * _1myt1pz * 9.0f / 64.0f;
        dN->dN[10][1] = -_1mx2t1m3x * _1pz * 9.0f / 64.0f;
        dN->dN[10][2] = _1mx2t1m3x * _1my * 9.0f / 64.0f;

        dN->dN[11][0] = _p3m9x2m2x * _1myt1pz * 9.0f / 64.0f;
        dN->dN[11][1] = -_1mx2t1p3x * _1pz * 9.0f / 64.0f;
        dN->dN[11][2] = _1mx2t1p3x * _1my * 9.0f / 64.0f;

        dN->dN[12][0] = _m3m9x2m2x * _1pyt1mz * 9.0f / 64.0f;
        dN->dN[12][1] = _1mx2t1m3x * _1mz * 9.0f / 64.0f;
        dN->dN[12][2] = -_1mx2t1m3x * _1py * 9.0f / 64.0f;

        dN->dN[13][0] = _p3m9x2m2x * _1pyt1mz * 9.0f / 64.0f;
        dN->dN[13][1] = _1mx2t1p3x * _1mz * 9.0f / 64.0f;
        dN->dN[13][2] = -_1mx2t1p3x * _1py * 9.0f / 64.0f;

        dN->dN[14][0] = _m3m9x2m2x * _1pyt1pz * 9.0f / 64.0f;
        dN->dN[14][1] = _1mx2t1m3x * _1pz * 9.0f / 64.0f;
        dN->dN[14][2] = _1mx2t1m3x * _1py * 9.0f / 64.0f;

        dN->dN[15][0] = _p3m9x2m2x * _1pyt1pz * 9.0f / 64.0f;
        dN->dN[15][1] = _1mx2t1p3x * _1pz * 9.0f / 64.0f;
        dN->dN[15][2] = _1mx2t1p3x * _1py * 9.0f / 64.0f;

        // Edge nodes along Y gradients (16-23)
        float _m3m9y2m2y = -_3m9y2 - _2y;
        float _p3m9y2m2y = _3m9y2 - _2y;
        float _1my2t1m3y = _1my2 * _1m3y;
        float _1my2t1p3y = _1my2 * _1p3y;

        dN->dN[16][0] = -_1my2t1m3y * _1mz * 9.0f / 64.0f;
        dN->dN[16][1] = _m3m9y2m2y * _1mxt1mz * 9.0f / 64.0f;
        dN->dN[16][2] = -_1my2t1m3y * _1mx * 9.0f / 64.0f;

        dN->dN[17][0] = -_1my2t1p3y * _1mz * 9.0f / 64.0f;
        dN->dN[17][1] = _p3m9y2m2y * _1mxt1mz * 9.0f / 64.0f;
        dN->dN[17][2] = -_1my2t1p3y * _1mx * 9.0f / 64.0f;

        dN->dN[18][0] = _1my2t1m3y * _1mz * 9.0f / 64.0f;
        dN->dN[18][1] = _m3m9y2m2y * _1pxt1mz * 9.0f / 64.0f;
        dN->dN[18][2] = -_1my2t1m3y * _1px * 9.0f / 64.0f;

        dN->dN[19][0] = _1my2t1p3y * _1mz * 9.0f / 64.0f;
        dN->dN[19][1] = _p3m9y2m2y * _1pxt1mz * 9.0f / 64.0f;
        dN->dN[19][2] = -_1my2t1p3y * _1px * 9.0f / 64.0f;

        dN->dN[20][0] = -_1my2t1m3y * _1pz * 9.0f / 64.0f;
        dN->dN[20][1] = _m3m9y2m2y * _1mxt1pz * 9.0f / 64.0f;
        dN->dN[20][2] = _1my2t1m3y * _1mx * 9.0f / 64.0f;

        dN->dN[21][0] = -_1my2t1p3y * _1pz * 9.0f / 64.0f;
        dN->dN[21][1] = _p3m9y2m2y * _1mxt1pz * 9.0f / 64.0f;
        dN->dN[21][2] = _1my2t1p3y * _1mx * 9.0f / 64.0f;

        dN->dN[22][0] = _1my2t1m3y * _1pz * 9.0f / 64.0f;
        dN->dN[22][1] = _m3m9y2m2y * _1pxt1pz * 9.0f / 64.0f;
        dN->dN[22][2] = _1my2t1m3y * _1px * 9.0f / 64.0f;

        dN->dN[23][0] = _1my2t1p3y * _1pz * 9.0f / 64.0f;
        dN->dN[23][1] = _p3m9y2m2y * _1pxt1pz * 9.0f / 64.0f;
        dN->dN[23][2] = _1my2t1p3y * _1px * 9.0f / 64.0f;

        // Edge nodes along Z gradients (24-31)
        float _m3m9z2m2z = -_3m9z2 - _2z;
        float _p3m9z2m2z = _3m9z2 - _2z;
        float _1mz2t1m3z = _1mz2 * _1m3z;
        float _1mz2t1p3z = _1mz2 * _1p3z;

        dN->dN[24][0] = -_1mz2t1m3z * _1my * 9.0f / 64.0f;
        dN->dN[24][1] = -_1mz2t1m3z * _1mx * 9.0f / 64.0f;
        dN->dN[24][2] = _m3m9z2m2z * _1mxt1my * 9.0f / 64.0f;

        dN->dN[25][0] = -_1mz2t1p3z * _1my * 9.0f / 64.0f;
        dN->dN[25][1] = -_1mz2t1p3z * _1mx * 9.0f / 64.0f;
        dN->dN[25][2] = _p3m9z2m2z * _1mxt1my * 9.0f / 64.0f;

        dN->dN[26][0] = -_1mz2t1m3z * _1py * 9.0f / 64.0f;
        dN->dN[26][1] = _1mz2t1m3z * _1mx * 9.0f / 64.0f;
        dN->dN[26][2] = _m3m9z2m2z * _1mxt1py * 9.0f / 64.0f;

        dN->dN[27][0] = -_1mz2t1p3z * _1py * 9.0f / 64.0f;
        dN->dN[27][1] = _1mz2t1p3z * _1mx * 9.0f / 64.0f;
        dN->dN[27][2] = _p3m9z2m2z * _1mxt1py * 9.0f / 64.0f;

        dN->dN[28][0] = _1mz2t1m3z * _1my * 9.0f / 64.0f;
        dN->dN[28][1] = -_1mz2t1m3z * _1px * 9.0f / 64.0f;
        dN->dN[28][2] = _m3m9z2m2z * _1pxt1my * 9.0f / 64.0f;

        dN->dN[29][0] = _1mz2t1p3z * _1my * 9.0f / 64.0f;
        dN->dN[29][1] = -_1mz2t1p3z * _1px * 9.0f / 64.0f;
        dN->dN[29][2] = _p3m9z2m2z * _1pxt1my * 9.0f / 64.0f;

        dN->dN[30][0] = _1mz2t1m3z * _1py * 9.0f / 64.0f;
        dN->dN[30][1] = _1mz2t1m3z * _1px * 9.0f / 64.0f;
        dN->dN[30][2] = _m3m9z2m2z * _1pxt1py * 9.0f / 64.0f;

        dN->dN[31][0] = _1mz2t1p3z * _1py * 9.0f / 64.0f;
        dN->dN[31][1] = _1mz2t1p3z * _1px * 9.0f / 64.0f;
        dN->dN[31][2] = _p3m9z2m2z * _1pxt1py * 9.0f / 64.0f;
    }
}

// Helper: Convert world position to reference coordinates [-1,1]^3
// c0 is the cell corner (minimum), cell_size is the size of the cell
CUDA_CALLABLE inline Vec3f worldToReference(
    const Vec3f& pos,
    const Vec3f& c0,
    const Vec3f& cell_size)
{
    // Map from [c0, c0+cell_size] to [-1, 1]
    Vec3f local = (pos - c0) / cell_size; // [0, 1]
    return local * 2.0f - Vec3f(1.0f);    // [-1, 1]
}

// Helper: Get cell corner from cell indices
CUDA_CALLABLE inline Vec3f getCellCorner(
    uint32_t ix, uint32_t iy, uint32_t iz,
    const Vec3f& domain_min,
    const Vec3f& cell_size)
{
    return Vec3f(
        domain_min.x + ix * cell_size.x,
        domain_min.y + iy * cell_size.y,
        domain_min.z + iz * cell_size.z
    );
}

} // namespace cudasph
