CXX = g++
CC  = gcc

TARGET = inference

# Can also use make MODEL_PATH=chemin/vers/modele.txt
MODEL_PATH = ../models/CNN_mnist_aug_20261123_110348/best_epoch.txt

include sources.mk

COMMON_FLAGS = -O3 -Wall -Wextra $(INCLUDES) $(OPENCV_CFLAGS)
CXXFLAGS = -std=c++17 $(COMMON_FLAGS) -DMODEL_PATH=\"$(MODEL_PATH)\"
CFLAGS = -std=c11 $(COMMON_FLAGS)
LDFLAGS = $(OPENCV_LIBS)

OBJS = $(CXX_SRCS:.cpp=.o) $(C_SRCS:.c=.o)

all: $(TARGET)

$(TARGET): $(OBJS)
	$(CXX) $(OBJS) -o $(TARGET) $(LDFLAGS)

%.o: %.cpp $(HDRS)
	$(CXX) $(CXXFLAGS) -c $< -o $@
	
%.o: %.c $(HDRS)
	$(CC) $(CFLAGS) -c $< -o $@

run: $(TARGET)
	./$(TARGET)

clean:
	rm -f $(TARGET) $(OBJS)

.PHONY: all run clean