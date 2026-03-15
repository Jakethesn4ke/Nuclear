#include "simulation.h"
#include <openvdb/tools/VolumeAdvect.h>
#include <openvdb/tools/Interpolation.h>
#include <openvdb/tools/GridOperators.h>
#include <openvdb/tools/PoissonSolver.h>
#include <openvdb/math/Operators.h>
#include <openvdb/tools/ParticlesToLevelSet.h>
#include <openvdb/tools/LevelSetSphere.h>
#include <openvdb/tools/Filter.h>
#include <openvdb/tools/ValueTransformer.h>
#include <iostream>
#include <cmath>

Simulation::Simulation() {
    openvdb::initialize();
    ambientTemperature = 293.0f; // Kelvin
    shockwaveIntensity = 500.0f;
    buoyancyAlpha = 0.05f;
    buoyancyBeta = 0.1f;
    vorticityStrength = 2.0f;

    densityGrid = openvdb::FloatGrid::create(0.0f);
    temperatureGrid = openvdb::FloatGrid::create(ambientTemperature);
    sootGrid = openvdb::FloatGrid::create(0.0f);
    velocityGrid = openvdb::Vec3SGrid::create(openvdb::Vec3f(0.0f, 0.0f, 0.0f));

    densityGrid->setGridClass(openvdb::GRID_FOG_VOLUME);
    temperatureGrid->setGridClass(openvdb::GRID_FOG_VOLUME);
    sootGrid->setGridClass(openvdb::GRID_FOG_VOLUME);
    velocityGrid->setGridClass(openvdb::GRID_STAGGERED);
}

Simulation::~Simulation() {}

void Simulation::initialize() {
    std::cout << "Initializing Simulation..." << std::endl;
    // Create initial fireball
    openvdb::math::Vec3s center(0.0f, 10.0f, 0.0f);
    float radius = 5.0f;

    densityGrid = openvdb::FloatGrid::create(0.0f);
    temperatureGrid = openvdb::FloatGrid::create(ambientTemperature);
    sootGrid = openvdb::FloatGrid::create(0.0f);
    velocityGrid = openvdb::Vec3SGrid::create(openvdb::math::Vec3s(0.0f));

    densityGrid->setName("density");
    temperatureGrid->setName("temperature");
    sootGrid->setName("soot");
    velocityGrid->setName("velocity");

    // Fill the sphere with high temperature and density
    openvdb::FloatGrid::Accessor densAcc = densityGrid->getAccessor();
    openvdb::FloatGrid::Accessor tempAcc = temperatureGrid->getAccessor();
    openvdb::FloatGrid::Accessor sootAcc = sootGrid->getAccessor();

    int iradius = static_cast<int>(radius);
    for (int i = -iradius; i <= iradius; ++i) {
        for (int j = -iradius; j <= iradius; ++j) {
            for (int k = -iradius; k <= iradius; ++k) {
                openvdb::math::Vec3s p(i, j + center.y(), k);
                float dist = (p - center).length();
                if (dist <= radius) {
                    openvdb::Coord xyz(i, static_cast<int>(j + center.y()), k);
                    float falloff = 1.0f - (dist / radius);
                    densAcc.setValue(xyz, 100.0f * falloff);
                    tempAcc.setValue(xyz, 10000.0f * falloff + ambientTemperature); // Very hot
                    sootAcc.setValue(xyz, 50.0f * falloff);
                }
            }
        }
    }
}

void Simulation::addSourcing(float dt, int frame) {
    if (frame > 24) return; // Only source for first second

    openvdb::math::Vec3s center(0.0f, 10.0f, 0.0f);
    float radius = 5.0f;

    openvdb::FloatGrid::Accessor densAcc = densityGrid->getAccessor();
    openvdb::FloatGrid::Accessor tempAcc = temperatureGrid->getAccessor();
    openvdb::FloatGrid::Accessor sootAcc = sootGrid->getAccessor();
    openvdb::Vec3SGrid::Accessor velAcc = velocityGrid->getAccessor();

    int iradius = static_cast<int>(radius);
    for (int i = -iradius; i <= iradius; ++i) {
        for (int j = -iradius; j <= iradius; ++j) {
            for (int k = -iradius; k <= iradius; ++k) {
                openvdb::math::Vec3s p(i, j + center.y(), k);
                float dist = (p - center).length();
                if (dist <= radius) {
                    openvdb::Coord xyz(i, static_cast<int>(j + center.y()), k);
                    float falloff = 1.0f - (dist / radius);

                    float currentDens = densAcc.getValue(xyz);
                    densAcc.setValue(xyz, currentDens + 50.0f * falloff * dt);

                    float currentTemp = tempAcc.getValue(xyz);
                    tempAcc.setValue(xyz, currentTemp + 5000.0f * falloff * dt);

                    float currentSoot = sootAcc.getValue(xyz);
                    sootAcc.setValue(xyz, currentSoot + 25.0f * falloff * dt);

                    // Shockwave velocity outward
                    openvdb::math::Vec3s dir = p - center;
                    if (dir.length() > 0.001f) {
                         dir.normalize();
                         openvdb::math::Vec3s currentVel = velAcc.getValue(xyz);
                         velAcc.setValue(xyz, currentVel + dir * shockwaveIntensity * falloff * dt);
                    }
                }
            }
        }
    }
}

void Simulation::step(float dt, int frame) {
    std::cout << "Simulating Frame " << frame << "..." << std::endl;
    addSourcing(dt, frame);
    applyForces(dt, frame);
    applyVorticityConfinement(dt);
    advect(dt);
    solvePressure(dt);
}

void Simulation::applyForces(float dt, int frame) {
    // Buoyancy based on Boussinesq approximation

    // Convert to explicit array of coordinates to use OpenMP parallel for,
    // avoiding the need for `openvdb::tools::foreach` and accessors per voxel inside the functor.
    std::vector<openvdb::Coord> coords;
    for (auto iter = velocityGrid->cbeginValueOn(); iter; ++iter) {
        coords.push_back(iter.getCoord());
    }

    #pragma omp parallel
    {
        openvdb::FloatGrid::ConstAccessor tempAcc = temperatureGrid->getConstAccessor();
        openvdb::FloatGrid::ConstAccessor densAcc = densityGrid->getConstAccessor();
        openvdb::Vec3SGrid::Accessor velAcc = velocityGrid->getAccessor();

        #pragma omp for schedule(dynamic)
        for (size_t i = 0; i < coords.size(); ++i) {
            openvdb::Coord xyz = coords[i];

            float temp = tempAcc.getValue(xyz);
            float dens = densAcc.getValue(xyz);

            float buoyancyForce = buoyancyAlpha * (temp - ambientTemperature) - buoyancyBeta * dens;

            openvdb::math::Vec3s vel = velAcc.getValue(xyz);
            vel.y() += buoyancyForce * dt;

            // Rayleigh-Taylor instabilities - noise based density perturbations at boundaries
            // Extremely simplified implicit procedural noise representation
            float noise = std::sin(xyz.x() * 0.5f) * std::cos(xyz.z() * 0.5f) * std::sin(xyz.y() * 0.3f);
            if (dens > 5.0f && dens < 20.0f) { // Boundary density
                 vel.x() += noise * 5.0f * dt;
                 vel.z() -= noise * 5.0f * dt;
            }

            velAcc.setValue(xyz, vel);
        }
    }

    // Wilson cloud logic (first 48 frames) - a rapid drop in temperature leading to condensation
    if (frame < 48) {
        std::vector<openvdb::Coord> densCoords;
        for (auto iter = densityGrid->cbeginValueOn(); iter; ++iter) {
            densCoords.push_back(iter.getCoord());
        }

        #pragma omp parallel
        {
            openvdb::FloatGrid::Accessor densAcc = densityGrid->getAccessor();
            #pragma omp for schedule(dynamic)
            for (size_t i = 0; i < densCoords.size(); ++i) {
                openvdb::Coord xyz = densCoords[i];
                float y = xyz.y();
                if (y > 5.0f && y < 15.0f) {
                    float dist = std::sqrt(xyz.x()*xyz.x() + xyz.z()*xyz.z());
                    if (dist > 15.0f && dist < 20.0f) {
                        densAcc.setValue(xyz, densAcc.getValue(xyz) + 10.0f * dt);
                    }
                }
            }
        }
    }
}

void Simulation::applyVorticityConfinement(float dt) {
    // Advanced vorticity confinement
    openvdb::Vec3SGrid::Ptr curlGrid = openvdb::tools::curl(*velocityGrid);
    openvdb::FloatGrid::Ptr curlMagGrid = openvdb::FloatGrid::create(0.0f);
    curlMagGrid->topologyUnion(*curlGrid);

    std::vector<openvdb::Coord> curlCoords;
    for (auto iter = curlGrid->cbeginValueOn(); iter; ++iter) {
        curlCoords.push_back(iter.getCoord());
    }

    #pragma omp parallel
    {
        openvdb::Vec3SGrid::ConstAccessor cAcc = curlGrid->getConstAccessor();
        openvdb::FloatGrid::Accessor mAcc = curlMagGrid->getAccessor();
        #pragma omp for schedule(dynamic)
        for (size_t i = 0; i < curlCoords.size(); ++i) {
            openvdb::Coord xyz = curlCoords[i];
            mAcc.setValue(xyz, cAcc.getValue(xyz).length());
        }
    }

    openvdb::Vec3SGrid::Ptr curlMagGradGrid = openvdb::tools::gradient(*curlMagGrid);
    velocityGrid->topologyUnion(*curlMagGradGrid);

    std::vector<openvdb::Coord> gradCoords;
    for (auto iter = curlMagGradGrid->cbeginValueOn(); iter; ++iter) {
        gradCoords.push_back(iter.getCoord());
    }

    #pragma omp parallel
    {
        openvdb::Vec3SGrid::ConstAccessor gradAcc = curlMagGradGrid->getConstAccessor();
        openvdb::Vec3SGrid::ConstAccessor curlAcc = curlGrid->getConstAccessor();
        openvdb::Vec3SGrid::Accessor velAcc = velocityGrid->getAccessor();

        #pragma omp for schedule(dynamic)
        for (size_t i = 0; i < gradCoords.size(); ++i) {
            openvdb::Coord xyz = gradCoords[i];
            openvdb::math::Vec3s N = gradAcc.getValue(xyz);
            if (N.length() > 0.0001f) {
                N.normalize();
                openvdb::math::Vec3s curl = curlAcc.getValue(xyz);
                openvdb::math::Vec3s force = vorticityStrength * N.cross(curl);

                openvdb::math::Vec3s vel = velAcc.getValue(xyz);
                vel += force * dt;
                velAcc.setValue(xyz, vel);
            }
        }
    }
}

void Simulation::advect(float dt) {
    // Semi-Lagrangian Advection
    openvdb::tools::VolumeAdvection<openvdb::Vec3SGrid> advection(*velocityGrid);

    openvdb::FloatGrid::Ptr newDensity = advection.advect<openvdb::FloatGrid, openvdb::tools::Sampler<1>>(*densityGrid, dt);
    densityGrid = newDensity;

    openvdb::FloatGrid::Ptr newTemp = advection.advect<openvdb::FloatGrid, openvdb::tools::Sampler<1>>(*temperatureGrid, dt);
    temperatureGrid = newTemp;

    openvdb::FloatGrid::Ptr newSoot = advection.advect<openvdb::FloatGrid, openvdb::tools::Sampler<1>>(*sootGrid, dt);
    sootGrid = newSoot;

    openvdb::Vec3SGrid::Ptr newVel = advection.advect<openvdb::Vec3SGrid, openvdb::tools::Sampler<1>>(*velocityGrid, dt);
    velocityGrid = newVel;
}

void Simulation::solvePressure(float dt) {
    // Ensure incompressible flow
    // Simplified Pressure projection
    openvdb::FloatGrid::Ptr divergenceGrid = openvdb::tools::divergence(*velocityGrid);
    openvdb::math::pcg::State state;

    openvdb::FloatGrid::Ptr pressureGrid = openvdb::FloatGrid::create(0.0f);
    pressureGrid->setTree(openvdb::tools::poisson::solve(divergenceGrid->tree(), state, false));

    // pressureGrid now holds pressure
    openvdb::Vec3SGrid::Ptr pressureGrad = openvdb::tools::gradient(*pressureGrid);

    velocityGrid->topologyUnion(*pressureGrad);

    std::vector<openvdb::Coord> pGradCoords;
    for (auto iter = pressureGrad->cbeginValueOn(); iter; ++iter) {
        pGradCoords.push_back(iter.getCoord());
    }

    #pragma omp parallel
    {
        openvdb::Vec3SGrid::ConstAccessor pGradAcc = pressureGrad->getConstAccessor();
        openvdb::Vec3SGrid::Accessor velAcc = velocityGrid->getAccessor();

        #pragma omp for schedule(dynamic)
        for (size_t i = 0; i < pGradCoords.size(); ++i) {
            openvdb::Coord xyz = pGradCoords[i];
            openvdb::math::Vec3s grad = pGradAcc.getValue(xyz);
            openvdb::math::Vec3s vel = velAcc.getValue(xyz);
            vel -= grad;
            velAcc.setValue(xyz, vel);
        }
    }
}
