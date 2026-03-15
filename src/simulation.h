#pragma once

#include <openvdb/openvdb.h>

class Simulation {
public:
    Simulation();
    ~Simulation();

    void initialize();
    void step(float dt, int frame);

    openvdb::FloatGrid::Ptr getDensity() const { return densityGrid; }
    openvdb::FloatGrid::Ptr getTemperature() const { return temperatureGrid; }
    openvdb::FloatGrid::Ptr getSoot() const { return sootGrid; }

private:
    void advect(float dt);
    void applyForces(float dt, int frame);
    void applyVorticityConfinement(float dt);
    void solvePressure(float dt);
    void addSourcing(float dt, int frame);

    openvdb::FloatGrid::Ptr densityGrid;
    openvdb::FloatGrid::Ptr temperatureGrid;
    openvdb::FloatGrid::Ptr sootGrid;
    openvdb::Vec3SGrid::Ptr velocityGrid;

    float ambientTemperature;
    float shockwaveIntensity;
    float buoyancyAlpha;
    float buoyancyBeta;
    float vorticityStrength;
};
