#include <iostream>
#include <chrono>

// OpenCV
#include <opencv2/opencv.hpp>

// dlib
#include <dlib/image_processing.h>
#include <dlib/image_io.h>
#include <dlib/image_processing/frontal_face_detector.h>
#include <dlib/image_io.h>
#include <dlib/opencv/cv_image.h>


void displayWebcam()
{
    // Open the default camera (usually device 0)
    cv::VideoCapture cap(0);

    // Check if the camera opened successfully
    if (!cap.isOpened()) {
        std::cerr << "Error: Could not open webcam." << std::endl;
        return;
    }

        
    cv::Mat frame;
    std::cout << "Press 'q' to quit the video feed." << std::endl;
    
    while (true) {
        cap >> frame; // Capture a new frame
        
        if (frame.empty()) {
            std::cerr << "Error: Captured empty frame." << std::endl;
            break;
        }
        
        cv::imshow("Webcam Feed", frame); // Show the frame

        // Exit on 'q' key press
        if (cv::waitKey(1) == 'q') {
            break;
        }
    }

    cap.release();              // Release the camera
    cv::destroyAllWindows();    // Close all OpenCV windows
}

void webcamLandmarkDetection()
{
    // Open the default camera (usually device 0)
    cv::VideoCapture cap(0);

    // Check if the camera opened successfully
    if (!cap.isOpened()) {
        std::cerr << "Error: Could not open webcam." << std::endl;
        return;
    }

    dlib::frontal_face_detector detector = dlib::get_frontal_face_detector();
    dlib::shape_predictor sp;
    dlib::deserialize("data/shape_predictor_68_face_landmarks.dat") >> sp;

    cv::Mat frame;
    std::cout << "Press 'q' to quit the video feed." << std::endl;

    
    while (true) {
        std::chrono::steady_clock::time_point begin = std::chrono::steady_clock::now();
        cap >> frame; // Capture a new frame
        
        if (frame.empty()) {
            std::cerr << "Error: Captured empty frame." << std::endl;
            break;
        }
        
        dlib::array2d<dlib::rgb_pixel> img;
        dlib::assign_image(img, dlib::cv_image<dlib::bgr_pixel>(frame));
        
        // detect faces in frame
        std::vector<dlib::rectangle> dets = detector(img);
        
        std::vector<dlib::full_object_detection> shapes;
        for (unsigned long j = 0; j < dets.size(); ++j)
        {
            dlib::full_object_detection shape = sp(img, dets[j]);
            shapes.push_back(shape);
        }
        
        // Print detection results to console instead of GUI
        if (!dets.empty()) {
            std::cout << "Detected " << dets.size() << " faces with " << shapes.size() << " landmark sets" << std::endl;
        }

        // Show OpenCV frame with basic face rectangles
        for (const auto& det : dets) {
            cv::rectangle(frame, cv::Point(det.left(), det.top()), cv::Point(det.right(), det.bottom()), cv::Scalar(0, 255, 0), 2);
        }
        cv::imshow("Webcam Feed", frame);

        // Exit on 'q' key press
        if (cv::waitKey(1) == 'q') {
            break;
        }
        std::chrono::steady_clock::time_point end = std::chrono::steady_clock::now();
        auto dur = std::chrono::duration_cast<std::chrono::milliseconds>(end - begin);
        std::cout << "FPS: " << (1000 / dur.count()) << " (" << dur.count() << "ms)" << std::endl;
    }
        
    cap.release();              // Release the camera
    cv::destroyAllWindows();    // Close all OpenCV windows
}
    
    
int main() {
    webcamLandmarkDetection();
    return 0;
}
