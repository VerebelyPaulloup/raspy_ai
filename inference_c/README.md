Lancer 

```bash
pkill rpicam-vid
./build_tool.sh || exit 1
rpicam-vid -t 0 --codec yuv420 --width 128 --height 128 --framerate 30 \
  --roi 0.359,0.25,0.281,0.5 --listen --nopreview -o tcp://0.0.0.0:5000 &
sleep 2
./inference
```



Mode selection for 128:128:12:P(30)
    SRGGB10_CSI2P,1536x864/120.135 - Score: 1827.67
    SRGGB10_CSI2P,2304x1296/56.0255 - Score: 2127.67
    SRGGB10_CSI2P,4608x2592/14.3536 - Score: 34320.5
Stream configuration adjusted
[3:20:25.674988293] [60160]  INFO Camera camera.cpp:1215 configuring streams: (0) 128x128-YUV420/sYCC (1) 1536x864-BGGR_PISP_COMP1/RAW
[3:20:25.675040238] [60164]  INFO RPI pisp.cpp:1485 Sensor: /base/axi/pcie@1000120000/rp1/i2c@88000/imx708@1a - Selected sensor format: 1536x864-SBGGR10_1X10/RAW - Selected CFE format: 1536x864-PC1B/RAW
[ WARN:0@0.506] global cap_gstreamer.cpp:1777 open OpenCV | GStreamer warning: Cannot query video position: status=0, value=-1, duration=-1
Temperature: 58.95 C
Chiffre: 1
FPS: 31.8 | attente camera 31.34 ms | pretraitement 0.07 ms | inference 0.037 ms | sortie 0.02 ms
Temperature: 59.5 C
FPS: 30.0 | attente camera 33.19 ms | pretraitement 0.07 ms | inference 0.036 ms | sortie 0.02 ms
FPS: 30.0 | attente camera 33.19 ms | pretraitement 0.08 ms | inference 0.039 ms | sortie 0.02 ms
Temperature: 58.4 C
FPS: 30.0 | attente camera 33.16 ms | pretraitement 0.11 ms | inference 0.049 ms | sortie 0.03 ms
FPS: 30.0 | attente camera 33.10 ms | pretraitement 0.11 ms | inference 0.049 ms | sortie 0.03 ms
Temperature: 57.3 C
FPS: 30.0 | attente camera 33.12 ms | pretraitement 0.12 ms | inference 0.052 ms | sortie 0.03 ms
FPS: 30.0 | attente camera 33.13 ms | pretraitement 0.11 ms | inference 0.048 ms | sortie 0.02 ms
Temperature: 57.85 C
FPS: 30.0 | attente camera 33.18 ms | pretraitement 0.10 ms | inference 0.045 ms | sortie 0.02 ms
FPS: 30.0 | attente camera 33.09 ms | pretraitement 0.11 ms | inference 0.051 ms | sortie 0.03 ms
Temperature: 57.3 C
FPS: 30.0 | attente camera 33.14 ms | pretraitement 0.11 ms | inference 0.047 ms | sortie 0.02 ms
FPS: 30.0 | attente camera 33.10 ms | pretraitement 0.12 ms | inference 0.048 ms | sortie 0.03 ms
Temperature: 56.75 C
FPS: 30.0 | attente camera 33.14 ms | pretraitement 0.11 ms | inference 0.046 ms | sortie 0.02 ms
FPS: 30.0 | attente camera 33.14 ms | pretraitement 0.11 ms | inference 0.046 ms | sortie 0.02 ms
Temperature: 56.2 C
FPS: 30.0 | attente camera 33.13 ms | pretraitement 0.11 ms | inference 0.048 ms | sortie 0.02 ms
FPS: 30.0 | attente camera 33.13 ms | pretraitement 0.11 ms | inference 0.047 ms | sortie 0.03 ms
Temperature: 56.75 C
FPS: 30.0 | attente camera 33.15 ms | pretraitement 0.10 ms | inference 0.045 ms | sortie 0.02 ms
FPS: 30.0 | attente camera 33.17 ms | pretraitement 0.11 ms | inference 0.046 ms | sortie 0.02 ms
Temperature: 57.3 C
FPS: 30.0 | attente camera 33.11 ms | pretraitement 0.10 ms | inference 0.045 ms | sortie 0.02 ms
FPS: 30.0 | attente camera 33.15 ms | pretraitement 0.11 ms | inference 0.047 ms | sortie 0.02 ms
Temperature: 57.3 C
FPS: 30.0 | attente camera 33.12 ms | pretraitement 0.12 ms | inference 0.051 ms | sortie 0.03 ms
FPS: 30.0 | attente camera 33.12 ms | pretraitement 0.12 ms | inference 0.050 ms | sortie 0.03 ms
Chiffre: 7
