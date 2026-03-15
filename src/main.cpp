#include "simulation.h"
#include "renderer.h"
#include <iostream>
#include <cstdlib>

int main() {
    std::cout << "Starting Nuclear Explosion Simulation..." << std::endl;

    Simulation sim;
    sim.initialize();

    Camera cam;
    cam.position = Imath::V3f(0.0f, 20.0f, -50.0f);
    cam.lookAt = Imath::V3f(0.0f, 20.0f, 0.0f);
    cam.up = Imath::V3f(0.0f, 1.0f, 0.0f);
    cam.fov = 45.0f;
    cam.width = 1920;  // Film-grade resolution
    cam.height = 1080;

    Renderer renderer(cam);

    int numFrames = 480; // 20 seconds at 24 FPS
    float dt = 1.0f / 24.0f;

    for (int frame = 1; frame <= numFrames; ++frame) {
        sim.step(dt, frame);

        renderer.renderFrame(sim.getDensity(),
                             sim.getTemperature(),
                             sim.getSoot(),
                             frame);
    }

    std::cout << "Simulation and Rendering Complete." << std::endl;
    std::cout << "Encoding video with FFmpeg..." << std::endl;

    // Use system call to FFmpeg to stitch EXR frames to ProRes 4444 video
    int result = std::system("ffmpeg -y -framerate 24 -i frame_%04d.exr -c:v prores_ks -profile:v 4444 -pix_fmt yuva444p10le nuclear_explosion.mov");

    if (result == 0) {
        std::cout << "Video successfully encoded to nuclear_explosion.mov" << std::endl;
    } else {
        std::cerr << "Error encoding video!" << std::endl;
    }

    return 0;
}
