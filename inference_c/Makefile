CXX = g++
CC  = gcc

TARGET = inference

# Can also use make MODEL_PATH=chemin/vers/modele.txt
MODEL_PATH = ../models/MLP_mnist_20261125_121346/best_epoch.txt

include sources.mk

# Focus on the Pi 5 -mcpu=native enables NEON/dotprod
# Override if needed: make CPU_FLAGS=-mcpu=cortex-a76
ifeq ($(shell uname -m),aarch64)
CPU_FLAGS ?= -mcpu=native
else
CPU_FLAGS ?= -march=native
endif

# -flto=auto : link-time optimization across main.cpp / neural_network.cpp / Traitement
# -DNDEBUG : removes assert()
OPT_FLAGS = -O3 $(CPU_FLAGS) -flto=auto -DNDEBUG -pipe

COMMON_FLAGS = $(OPT_FLAGS) -pthread -Wall -Wextra $(INCLUDES) $(OPENCV_CFLAGS)
CXXFLAGS = -std=c++17 $(COMMON_FLAGS) -DMODEL_PATH=\"$(MODEL_PATH)\"
CFLAGS = -std=c11 $(COMMON_FLAGS)
LDFLAGS = $(OPT_FLAGS) -pthread -Wl,-O1 -Wl,--as-needed $(OPENCV_LIBS)

# MLP dense layers, let GCC reorder the float additions of sum += w*x so the loop
# is vectorized with NEON. Only for neural_network.o, NaN/Inf
NN_MATH_FLAGS = -fno-math-errno -fno-trapping-math -fno-signed-zeros -fassociative-math
neural_network.o: CXXFLAGS += $(NN_MATH_FLAGS)

# Parallel jobs for the OpenCV build
JOBS ?= $(shell nproc)

OBJS = $(CXX_SRCS:.cpp=.o) $(C_SRCS:.c=.o)

all: $(TARGET)

# Wait for opencv's compilation result
$(OBJS): | $(OPENCV_STAMP)

# Rebuild everything when the compiler or the flags change
FLAGS_STAMP = .build_flags
BUILD_ID = $(CXX) $(CC) $(COMMON_FLAGS) $(NN_MATH_FLAGS) $(LDFLAGS) $(MODEL_PATH)
$(FLAGS_STAMP): FORCE
	@echo '$(BUILD_ID)' | cmp -s - $@ || echo '$(BUILD_ID)' > $@
$(OBJS) $(TARGET): $(FLAGS_STAMP)

$(TARGET): $(OBJS)
	$(CXX) $(OBJS) -o $(TARGET) $(LDFLAGS)

%.o: %.cpp $(HDRS)
	$(CXX) $(CXXFLAGS) -c $< -o $@
	
%.o: %.c $(HDRS)
	$(CC) $(CFLAGS) -c $< -o $@

# cmake installed locally with pip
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
		-DCMAKE_C_FLAGS="$(CPU_FLAGS)" -DCMAKE_CXX_FLAGS="$(CPU_FLAGS)" \
		-DCMAKE_INSTALL_PREFIX=$(OPENCV_INSTALL) \
		-DBUILD_LIST=core,imgproc,imgcodecs,videoio \
		-DBUILD_SHARED_LIBS=OFF \
		-DOPENCV_GENERATE_PKGCONFIG=ON \
		-DWITH_GSTREAMER=ON \
		-DBUILD_TESTS=OFF -DBUILD_PERF_TESTS=OFF -DBUILD_EXAMPLES=OFF \
		-DBUILD_opencv_apps=OFF -DBUILD_DOCS=OFF
	$(CMAKE) --build $(OPENCV_BUILD) -j$(JOBS)
	$(CMAKE) --install $(OPENCV_BUILD)
	touch $@

run: $(TARGET)
	./$(TARGET)

# Benchmark on the MNIST test set, without camera or OpenCV (works on a PC)
# ./benchmark <model.txt> [images] [labels] [predictions.csv]
benchmark: benchmark.cpp neural_network.cpp neural_network.hpp
	$(CXX) -std=c++17 $(OPT_FLAGS) $(NN_MATH_FLAGS) -Wall -Wextra -I. benchmark.cpp neural_network.cpp -o $@

clean:
	rm -f $(TARGET) benchmark $(OBJS) $(FLAGS_STAMP)

# Remove opencv
clean-opencv:
	rm -rf opencv_build opencv_install

.PHONY: all run clean opencv clean-opencv FORCE