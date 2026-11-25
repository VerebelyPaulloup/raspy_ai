CXX = g++
CC  = gcc

TARGET = inference

# Can also use make MODEL_PATH=chemin/vers/modele.txt
MODEL_PATH = ../models/MLP_augmented_20261123_110212/best_epoch.txt

include sources.mk

COMMON_FLAGS = -O3 -Wall -Wextra $(INCLUDES) $(OPENCV_CFLAGS)
CXXFLAGS = -std=c++17 $(COMMON_FLAGS) -DMODEL_PATH=\"$(MODEL_PATH)\"
CFLAGS = -std=c11 $(COMMON_FLAGS)
LDFLAGS = $(OPENCV_LIBS)

OBJS = $(CXX_SRCS:.cpp=.o) $(C_SRCS:.c=.o)

all: $(TARGET)

# Wait for opencv's compilation result
$(OBJS): | $(OPENCV_STAMP)

$(TARGET): $(OBJS)
	$(CXX) $(OBJS) -o $(TARGET) $(LDFLAGS)

%.o: %.cpp $(HDRS)
	$(CXX) $(CXXFLAGS) -c $< -o $@
	
%.o: %.c $(HDRS)
	$(CC) $(CFLAGS) -c $< -o $@

# cmake installed locally with pip (no root needed)
CMAKE_VENV = $(CURDIR)/.cmake_venv
CMAKE      = $(CMAKE_VENV)/bin/cmake

$(CMAKE):
	python3 -m venv $(CMAKE_VENV)
	$(CMAKE_VENV)/bin/pip install cmake

# Compile opencv
opencv: $(OPENCV_STAMP)

$(OPENCV_STAMP): | $(CMAKE)
	$(CMAKE) -S $(OPENCV_SRC) -B $(OPENCV_BUILD) \
		-DCMAKE_BUILD_TYPE=Release \
		-DCMAKE_INSTALL_PREFIX=$(OPENCV_INSTALL) \
		-DBUILD_LIST=core,imgproc,imgcodecs,videoio \
		-DBUILD_SHARED_LIBS=OFF \
		-DOPENCV_GENERATE_PKGCONFIG=ON \
		-DWITH_GSTREAMER=ON \
		-DBUILD_TESTS=OFF -DBUILD_PERF_TESTS=OFF -DBUILD_EXAMPLES=OFF \
		-DBUILD_opencv_apps=OFF -DBUILD_DOCS=OFF
	$(CMAKE) --build $(OPENCV_BUILD) -j$$(nproc)
	$(CMAKE) --install $(OPENCV_BUILD)
	touch $@

run: $(TARGET)
	./$(TARGET)

clean:
	rm -f $(TARGET) $(OBJS)

# Remove opencv
clean-opencv:
	rm -rf opencv_build opencv_install

.PHONY: all run clean opencv clean-opencv