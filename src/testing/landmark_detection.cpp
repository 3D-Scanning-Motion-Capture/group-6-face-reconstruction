#include <dlib/image_processing/frontal_face_detector.h>
#include <dlib/image_processing/shape_predictor.h>
#include <dlib/image_processing.h>
#include <dlib/image_io.h>
#include <iostream>
#include <fstream>

#include <opencv2/opencv.hpp>

using namespace dlib;
using namespace std;


int main(int argc, char** argv)
{  
    try
    {
        if (argc == 1)
        {
            cout << "Call this program like this:" << endl;
            cout << "./face_landmark_detection_ex faces/*.jpg" << endl; 
            return 0;
        }

        // detector to get face bounding boxes
        frontal_face_detector detector = get_frontal_face_detector();
        // Shape predictor to get face landmarks
        shape_predictor sp;
        deserialize("../../../data/shape_predictor_68_face_landmarks.dat") >> sp;

        // Loop over all the images provided on the command line.
        for (int i = 1; i < argc; ++i)
        {
            cout << "processing image " << argv[i] << endl;
            array2d<rgb_pixel> img;
            load_image(img, argv[i]);
            // Make the image larger so we can detect small faces.
            pyramid_up(img);

            // Now tell the face detector to give us a list of bounding boxes
            // around all the faces in the image.
            std::vector<rectangle> dets = detector(img);
            cout << "Number of faces detected: " << dets.size() << endl;

            // Now we will go ask the shape_predictor to tell us the pose of
            // each face we detected.
            std::vector<full_object_detection> shapes;
            for (unsigned long j = 0; j < dets.size(); ++j)
            {
                full_object_detection shape = sp(img, dets[j]);
                cout << "Face " << j << " - number of landmarks: " << shape.num_parts() << endl;
                
                // Print all landmark coordinates
                for (unsigned long k = 0; k < shape.num_parts(); ++k)
                {
                    cout << "  Landmark " << k << ": (" << shape.part(k).x() << ", " << shape.part(k).y() << ")" << endl;
                }
                
            // Draw face rectangle
            dlib::draw_rectangle(img, dets[j], dlib::rgb_pixel(255, 0, 0));

            // Draw landmarks
            for (unsigned int i = 0; i < shape.num_parts(); ++i)
            {
                dlib::draw_solid_circle(img, shape.part(i), 2, dlib::rgb_pixel(0, 255, 0));
            }

                shapes.push_back(shape);
            }
            
            save_png(img, "landmarks.png");

            // Extract and save face chips
            dlib::array<array2d<rgb_pixel> > face_chips;
            extract_image_chips(img, get_face_chip_details(shapes), face_chips);
            
            // Save each face chip as a separate image
            for (unsigned long j = 0; j < face_chips.size(); ++j)
            {
                string output_filename = "face_" + to_string(i) + "_" + to_string(j) + ".jpg";
                save_jpeg(face_chips[j], output_filename);
                cout << "Saved face chip: " << output_filename << endl;
            }

            cout << "Finished processing " << argv[i] << endl << endl;
        }
    }
    catch (exception& e)
    {
        cout << "\nexception thrown!" << endl;
        cout << e.what() << endl;
    }
}