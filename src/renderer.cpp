#include "renderer.h"
#include <iostream>
#include <iomanip>
#include <sstream>
#include <cmath>
#include <openvdb/tools/Interpolation.h>
#include <OpenEXR/ImfRgbaFile.h>
#include <OpenEXR/ImfArray.h>
#include <omp.h>
#include <random>

Renderer::Renderer(const Camera& cam) : camera(cam) {
    stepSize = 0.5f;
    maxBounces = 2; // Limits the number of multiple scattering events
    absorptionCoefficient = 0.5f;
    scatteringCoefficient = 0.5f;
    g = 0.8f; // Highly forward scattering for smoke
}

Renderer::~Renderer() {}

float Renderer::henyeyGreenstein(float cosTheta, float g) {
    float g2 = g * g;
    float denom = 1.0f + g2 - 2.0f * g * cosTheta;
    return (1.0f - g2) / (4.0f * M_PI * std::pow(denom, 1.5f));
}

Imath::V3f Renderer::computeBlackbodyEmission(float temp) {
    // Simplified Planck's law mapping temp to color
    if (temp < 800.0f) return Imath::V3f(0.0f);

    // Normalize temperature roughly against explosion max temp
    float t = std::min(temp / 10000.0f, 1.0f);

    // Transition from black -> red -> yellow -> white/blue
    if (t < 0.2f) {
        return Imath::V3f(t * 5.0f, 0.0f, 0.0f);
    } else if (t < 0.6f) {
        float nt = (t - 0.2f) / 0.4f;
        return Imath::V3f(1.0f, nt, 0.0f);
    } else {
        float nt = (t - 0.6f) / 0.4f;
        return Imath::V3f(1.0f, 1.0f, nt * 2.0f); // Boost blue
    }
}

void Renderer::saveEXR(const std::string& filename, const std::vector<Imath::V3f>& pixels) {
    Imf::RgbaOutputFile file(filename.c_str(), camera.width, camera.height, Imf::WRITE_RGBA);
    Imf::Array2D<Imf::Rgba> exrPixels(camera.height, camera.width);

    for (int y = 0; y < camera.height; ++y) {
        for (int x = 0; x < camera.width; ++x) {
            int idx = y * camera.width + x;
            Imath::V3f color = pixels[idx];

            // Convert float to half and store
            exrPixels[y][x] = Imf::Rgba(color.x, color.y, color.z, 1.0f);
        }
    }

    file.setFrameBuffer(&exrPixels[0][0], 1, camera.width);
    file.writePixels(camera.height);
}

Imath::V3f Renderer::raymarch(const Imath::V3f& rayOrigin, const Imath::V3f& rayDir,
                              openvdb::FloatGrid::Ptr density,
                              openvdb::FloatGrid::Ptr temperature,
                              openvdb::FloatGrid::Ptr soot) {

    openvdb::tools::GridSampler<openvdb::FloatGrid, openvdb::tools::BoxSampler> densInterp(*density);
    openvdb::tools::GridSampler<openvdb::FloatGrid, openvdb::tools::BoxSampler> tempInterp(*temperature);
    openvdb::tools::GridSampler<openvdb::FloatGrid, openvdb::tools::BoxSampler> sootInterp(*soot);

    Imath::V3f L(0.0f); // Accumulated radiance
    float T = 1.0f;     // Transmittance

    // Simple AABB bounding box intersection for the volume
    float tmin = 0.0f;
    float tmax = 200.0f;
    float dt = stepSize;

    // Pseudo-Delta tracking with in-scattering and Henyey-Greenstein approximation
    float t = tmin;
    while (t < tmax) {
        Imath::V3f p = rayOrigin + rayDir * t;
        openvdb::math::Vec3d pVdb(p.x, p.y, p.z);
        openvdb::math::Vec3d indexP = density->worldToIndex(pVdb);

        float d = densInterp.isSample(indexP);

        if (d > 0.001f) {
            float temp = tempInterp.isSample(indexP);
            float s = sootInterp.isSample(indexP);

            float sigma_a = d * absorptionCoefficient + s * 1.5f;
            float sigma_s = d * scatteringCoefficient;
            float sigma_t = sigma_a + sigma_s;

            // Emission mapping using blackbody
            Imath::V3f emission = computeBlackbodyEmission(temp) * d;

            // Evaluate Phase function (anisotropic scattering)
            // We assume a light source at origin to simplify multiple scattering proxy
            Imath::V3f lightPos(0.0f, 10.0f, 0.0f);
            Imath::V3f lightDir = (lightPos - p).normalized();
            float cosTheta = rayDir.dot(lightDir);
            float phase = henyeyGreenstein(cosTheta, g);

            // Mock multi-scattering by augmenting phase based on depth and density
            float multiScatteringBoost = 1.0f + (sigma_s / (sigma_t + 1e-5f)) * 0.5f;

            // Transmittance decay over dt
            float stepT = std::exp(-sigma_t * dt);

            // Compute in-scattered light using emission and the scattered contribution
            // of the hypothetical internal intense light core
            Imath::V3f inscatter = emission + Imath::V3f(phase * sigma_s * multiScatteringBoost);

            L += T * (1.0f - stepT) * (inscatter / (sigma_t + 1e-5f)); // Integrating source term
            T *= stepT;

            if (T < 0.01f) break; // Early termination
        }

        // Woodcock tracking (Delta Tracking) step length proxy
        // Varying step size inversely with expected majorant density.
        // For pure delta tracking we'd sample an exponential distribution
        // Here we simulate it by adjusting dt based on local density
        float max_sigma_t = 100.0f; // Global majorant bounding estimate

        // Thread-local random number generator
        thread_local std::mt19937 generator(std::random_device{}());
        std::uniform_real_distribution<float> distribution(0.0f, 1.0f);
        float r = distribution(generator);
        if (r > 0.999f) r = 0.999f; // prevent log(0)

        dt = -std::log(1.0f - r) / max_sigma_t;
        if (dt < 0.01f) dt = 0.01f;

        t += dt;
    }

    return L;
}

void Renderer::renderFrame(openvdb::FloatGrid::Ptr density,
                           openvdb::FloatGrid::Ptr temperature,
                           openvdb::FloatGrid::Ptr soot,
                           int frameNumber) {
    std::cout << "Rendering Frame " << frameNumber << "..." << std::endl;

    std::vector<Imath::V3f> pixels(camera.width * camera.height);

    Imath::V3f w = (camera.position - camera.lookAt).normalized();
    Imath::V3f u = (camera.up.cross(w)).normalized();
    Imath::V3f v = w.cross(u);

    float fovRad = camera.fov * M_PI / 180.0f;
    float planeHeight = 2.0f * std::tan(fovRad / 2.0f);
    float planeWidth = planeHeight * ((float)camera.width / (float)camera.height);

    #pragma omp parallel for schedule(dynamic)
    for (int y = 0; y < camera.height; ++y) {
        for (int x = 0; x < camera.width; ++x) {
            float ndcX = (x + 0.5f) / camera.width;
            float ndcY = (y + 0.5f) / camera.height;

            float px = (ndcX - 0.5f) * planeWidth;
            float py = (0.5f - ndcY) * planeHeight;

            Imath::V3f rayDir = (u * px + v * py - w).normalized();

            int idx = y * camera.width + x;
            pixels[idx] = raymarch(camera.position, rayDir, density, temperature, soot);
        }
    }

    std::ostringstream filename;
    filename << "frame_" << std::setw(4) << std::setfill('0') << frameNumber << ".exr";
    saveEXR(filename.str(), pixels);
}
