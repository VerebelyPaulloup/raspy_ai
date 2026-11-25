INCLUDES = -I. -ITraitement -ILecture

CXX_SRCS = main.cpp \
           neural_network.cpp

C_SRCS = Traitement/Bmp2Matrix.c \
         Traitement/TraitementImage.c \
         Lecture/Bmp2Matrix.c

HDRS = neural_network.hpp \
       Traitement/Bmp2Matrix.h \
       Traitement/TraitementImage.h \
       Lecture/Bmp2Matrix.h

OPENCV_CFLAGS = $(shell pkg-config --cflags opencv)
OPENCV_LIBS   = $(shell pkg-config --libs opencv)