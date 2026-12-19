#ifndef SPH_CONSTANTS_CUH
#define SPH_CONSTANTS_CUH

struct Constants {
    float SMOOTHING_INV;
    float SMOOTHING_SQR;
    float SMOOTHING_INV_SQR;

    float POLYTROPIC_INV;
    float REST_DENSITY_INV;

    float HZ;
    float HALF_DT;

    float POLY6;
    float WENDLAND2;
};

inline __constant__ Constants CONSTANTS;

inline void uloadConstants(float smoothing_radius, float polytropic, float rest_density, float dt) {
    
    float smoothing_inv = (smoothing_radius != 0.0f) ? (1.0f / smoothing_radius) : 0.0f;
    Constants computed {

        .SMOOTHING_INV = smoothing_inv,
        .SMOOTHING_SQR = smoothing_radius * smoothing_radius,
        .SMOOTHING_INV_SQR = smoothing_inv * smoothing_inv,

        .POLYTROPIC_INV = 1.0f / polytropic,
        .REST_DENSITY_INV = 1.0f / rest_density,

        .HZ = 1.0f / dt,
        .HALF_DT = dt / 2.0f,

        .POLY6 = 1.5666815f
            * smoothing_inv
            * smoothing_inv
            * smoothing_inv
            * smoothing_inv
            * smoothing_inv
            * smoothing_inv
            * smoothing_inv
            * smoothing_inv
            * smoothing_inv,

        .WENDLAND2 = 3.3422538f
            * smoothing_inv
            * smoothing_inv
            * smoothing_inv
    };

    cudaMemcpyToSymbol(CONSTANTS, &computed, sizeof(computed));
}

#endif //SPH_CONSTANTS_CUH
