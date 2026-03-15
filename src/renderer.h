#pragma once

#include <openvdb/openvdb.h>
#include <ImathVec.h>
#include <string>

struct Camera {
    Imath::V3f position;
    Imath::V3f lookAt;
    Imath::V3f up;
    float fov; // in degrees
    int width;
    int height;
};

class Renderer {
public:
    Renderer(const Camera& cam);
    ~Renderer();

    void renderFrame(openvdb::FloatGrid::Ptr density,
                     openvdb::FloatGrid::Ptr temperature,
                     openvdb::FloatGrid::Ptr soot,
                     int frameNumber);

private:
    Imath::V3f raymarch(const Imath::V3f& rayOrigin, const Imath::V3f& rayDir,
                        openvdb::FloatGrid::Ptr density,
                        openvdb::FloatGrid::Ptr temperature,
                        openvdb::FloatGrid::Ptr soot);

    Imath::V3f computeBlackbodyEmission(float temp);
    float henyeyGreenstein(float cosTheta, float g);
    void saveEXR(const std::string& filename, const std::vector<Imath::V3f>& pixels);

    Camera camera;
    float stepSize;
    int maxBounces;
    float absorptionCoefficient;
    float scatteringCoefficient;
    float g; // Anisotropy
};
