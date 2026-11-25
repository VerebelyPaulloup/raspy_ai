# Lecture/ is not compiled: Traitement/Bmp2Matrix.c already contains
# everything from Lecture/Bmp2Matrix.c (compiling both = duplicate symbols)
INCLUDES = -I. -ITraitement

CXX_SRCS = main.cpp \
           neural_network.cpp

C_SRCS = Traitement/Bmp2Matrix.c \
         Traitement/TraitementImage.c

HDRS = neural_network.hpp \
       Traitement/Bmp2Matrix.h \
       Traitement/TraitementImage.h

OPENCV_SRC     = opencv
OPENCV_BUILD   = $(CURDIR)/opencv_build
OPENCV_INSTALL = $(CURDIR)/opencv_install

# OPENCV=system : use opencv4 already installed (ex. on the Pi)
# OPENCV=local  : compile the cloned opencv/ into opencv_install/
# Default : system if found, else local. Force with: make OPENCV=local
OPENCV ?= $(if $(shell pkg-config --exists opencv4 && echo y),system,local)

ifeq ($(OPENCV),system)
OPENCV_STAMP  =
OPENCV_CFLAGS = $(shell pkg-config --cflags opencv4)
OPENCV_LIBS   = $(shell pkg-config --libs opencv4)
else
OPENCV_STAMP  = $(OPENCV_INSTALL)/.done
OPENCV_PC     = $(firstword $(wildcard $(OPENCV_INSTALL)/lib*/pkgconfig/opencv*.pc))
OPENCV_CFLAGS = $(shell pkg-config --cflags $(OPENCV_PC))
OPENCV_LIBS   = $(shell pkg-config --static --libs $(OPENCV_PC))
endif