CXX = g++
CXXFLAGS = -std=c++17 -O3 -fopenmp -I/usr/include/Imath -I/usr/include/OpenEXR -I/usr/include/openvdb
LDFLAGS = -lopenvdb -ltbb -lOpenEXR -lImath -lIlmThread -lIex -lpthread

TARGET = render_explosion
SRCS = src/main.cpp src/simulation.cpp src/renderer.cpp
OBJS = $(SRCS:.cpp=.o)

all: $(TARGET)

$(TARGET): $(OBJS)
	$(CXX) $(CXXFLAGS) -o $@ $^ $(LDFLAGS)

%.o: %.cpp
	$(CXX) $(CXXFLAGS) -c -o $@ $<

clean:
	rm -f $(OBJS) $(TARGET)
