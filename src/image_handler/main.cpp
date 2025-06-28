#include <iostream>
#include <chrono>
#include <fstream>
#include <sstream>
#include <vector>
#include <filesystem>
#include <boost/algorithm/string.hpp>


// OpenCV
#include <opencv2/opencv.hpp>

// dlib
// #include <dlib/image_processing.h>
// #include <dlib/image_io.h>
// #include <dlib/image_processing/frontal_face_detector.h>
// #include <dlib/image_processing/render_face_detections.h>
// #include <dlib/image_io.h>
// #include <dlib/opencv/cv_image.h>
// #include <dlib/gui_widgets.h>

// face_recon
#include "ImageHandler.h"


namespace fs = std::filesystem;
int main()
{
    ImageHandler ih;
    std::string rootDir = "../../../";
    ih.setDirectory(rootDir + "data/aria_talebizadeh_eyeblink");

    // while(ih.nextFrame())
    // {
    //     cv::imshow("img", ih.getCurrentColorFrame());
    //     cv::waitKey(1);
    // }

    if (ih.loadIntrinsics(rootDir + "data/aria_talebizadeh_eyeblink/camera/c00_color_intrinsic.txt"))
    {
        std::cout << "Loaded camera intrinsics:" << std::endl;
        std::cout << "camera matrix:\n"
        << ih.getCameraMatrix() << std::endl;
        std::cout << ih.getDistCoeffs().size() << " distortion coefficients:\n"
        << ih.getDistCoeffs() << std::endl;
    }

    cv::Mat distorted = ih.getCurrentColorFrame();
    cv::Mat undistorted;
    ih.undistortImage(distorted, undistorted);

    // cv::imshow("Distorted", distorted);
    // cv::imshow("Undistorted", undistorted);
    // cv::waitKey(0);

    cv::imwrite("../output/distorted.png", distorted);
    cv::imwrite("../output/undistorted.png", undistorted);
}