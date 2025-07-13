import h5py
import numpy as np
from plyfile import PlyData, PlyElement

def load_bfm_from_h5(h5_path):
    """Load Basel Face Model from H5 file"""
    with h5py.File(h5_path, 'r') as f:
        # Try different possible key names for the mean shape
        shape_mean = None
        possible_keys = [
            'shape/model/mean',
            'shape/mean',
            'model/mean',
            'mean',
            'shapeMU',
            'shape_mu'
        ]

        for key in possible_keys:
            if key in f:
                shape_mean = f[key][:]
                print(f"Found shape mean at key: {key}")
                break

        # Also try to get face triangles/faces
        faces = None
        face_keys = ['shape/representer/cells', 'faces', 'triangles', 'tl', 'it']
        for key in face_keys:
            if key in f:
                faces = f[key][:]
                print(f"Found faces at key: {key}")
                break

        return shape_mean, faces

def save_bfm_as_ply(shape_mean, faces, landmark_indices, output_filename='bfm_with_landmarks.ply'):
    """Save BFM mesh as PLY with landmarks colored"""

    # Determine number of vertices
    num_vertices = shape_mean.size // 3
    print(f"Number of vertices: {num_vertices}")

    # Reshape vertices based on format
    if shape_mean.ndim == 1:
        # Try interleaved format first [x1,y1,z1,x2,y2,z2,...]
        vertices = shape_mean.reshape(-1, 3)
    else:
        vertices = shape_mean

    # Create vertex colors (default gray)
    vertex_colors = np.ones((num_vertices, 3)) * 200  # Gray color

    # Color the landmark vertices
    landmark_colors = {
        'jawline': [255, 0, 0],      # Red
        'r_eyebrow': [255, 165, 0],  # Orange
        'l_eyebrow': [255, 255, 0],  # Yellow
        'nose': [0, 255, 0],         # Green
        'r_eye': [0, 255, 255],      # Cyan
        'l_eye': [0, 0, 255],        # Blue
        'mouth': [255, 0, 255]       # Magenta
    }

    # Apply colors to landmarks
    for i, idx in enumerate(landmark_indices):
        idx_0based = idx - 1  # Convert to 0-based
        if 0 <= idx_0based < num_vertices:
            if i < 17:
                color = landmark_colors['jawline']
            elif i < 22:
                color = landmark_colors['r_eyebrow']
            elif i < 27:
                color = landmark_colors['l_eyebrow']
            elif i < 36:
                color = landmark_colors['nose']
            elif i < 42:
                color = landmark_colors['r_eye']
            elif i < 48:
                color = landmark_colors['l_eye']
            else:
                color = landmark_colors['mouth']

            vertex_colors[idx_0based] = color

    # Create vertex array with properties
    vertex_array = np.zeros(num_vertices,
                            dtype=[('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
                                   ('red', 'u1'), ('green', 'u1'), ('blue', 'u1')])

    vertex_array['x'] = vertices[:, 0]
    vertex_array['y'] = vertices[:, 1]
    vertex_array['z'] = vertices[:, 2]
    vertex_array['red'] = vertex_colors[:, 0].astype('u1')
    vertex_array['green'] = vertex_colors[:, 1].astype('u1')
    vertex_array['blue'] = vertex_colors[:, 2].astype('u1')

    # Create PLY elements
    vertex_element = PlyElement.describe(vertex_array, 'vertex')

    # Handle faces if available
    if faces is not None:
        print(f"Faces shape: {faces.shape}")

        # BFM faces might be 0-based or 1-based, and might need transposing
        if faces.shape[0] == 3:
            faces = faces.T

        # Create face array
        face_array = np.zeros(faces.shape[0],
                              dtype=[('vertex_indices', 'i4', (3,))])
        face_array['vertex_indices'] = faces

        face_element = PlyElement.describe(face_array, 'face')
        ply_data = PlyData([vertex_element, face_element])
    else:
        # Just vertices (point cloud)
        ply_data = PlyData([vertex_element])

    # Write PLY file
    ply_data.write(output_filename)
    print(f"Saved PLY file: {output_filename}")

def save_landmarks_only_ply(shape_mean, landmark_indices, output_filename='landmarks_only.ply'):
    """Save only the 68 landmark points as a PLY file"""

    num_vertices = shape_mean.size // 3

    # Reshape vertices
    if shape_mean.ndim == 1:
        vertices = shape_mean.reshape(-1, 3)
    else:
        vertices = shape_mean

    # Extract landmark vertices
    landmark_vertices = []
    landmark_colors = []

    for i, idx in enumerate(landmark_indices):
        idx_0based = idx - 1
        if 0 <= idx_0based < num_vertices:
            landmark_vertices.append(vertices[idx_0based])

            # Assign color based on region
            if i < 17:
                landmark_colors.append([255, 0, 0])      # Jawline - Red
            elif i < 22:
                landmark_colors.append([255, 165, 0])    # Right eyebrow - Orange
            elif i < 27:
                landmark_colors.append([255, 255, 0])    # Left eyebrow - Yellow
            elif i < 36:
                landmark_colors.append([0, 255, 0])      # Nose - Green
            elif i < 42:
                landmark_colors.append([0, 255, 255])    # Right eye - Cyan
            elif i < 48:
                landmark_colors.append([0, 0, 255])      # Left eye - Blue
            else:
                landmark_colors.append([255, 0, 255])    # Mouth - Magenta

    landmark_vertices = np.array(landmark_vertices)
    landmark_colors = np.array(landmark_colors)

    # Create vertex array
    vertex_array = np.zeros(len(landmark_vertices),
                            dtype=[('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
                                   ('red', 'u1'), ('green', 'u1'), ('blue', 'u1')])

    vertex_array['x'] = landmark_vertices[:, 0]
    vertex_array['y'] = landmark_vertices[:, 1]
    vertex_array['z'] = landmark_vertices[:, 2]
    vertex_array['red'] = landmark_colors[:, 0]
    vertex_array['green'] = landmark_colors[:, 1]
    vertex_array['blue'] = landmark_colors[:, 2]

    # Create and save PLY
    vertex_element = PlyElement.describe(vertex_array, 'vertex')
    PlyData([vertex_element]).write(output_filename)
    print(f"Saved landmarks-only PLY file: {output_filename}")

# Main execution
if __name__ == "__main__":
    # Your landmark indices
    landmark_indices = [
        22143, 22813, 22840, 23250, 44124, 45884, 47085, 47668,
        48188, 48708, 49299, 50498, 52457, 32022, 32386, 32359,
        32979, 38886, 39636, 40030, 40238, 40433, 41172, 41368,
        41578, 42011, 42646, 8291, 8305, 8314, 8320, 6783,
        7687, 8331, 8977, 9879, 1832, 3760, 5050, 6087,
        4546, 3516, 10731, 11758, 12919, 14859, 13191, 12157,
        5523, 6155, 7442, 8345, 9506, 10799, 11199, 10179,
        9277, 8374, 7471, 6566, 5909, 7322, 8354, 9386,
        10941, 9141, 8367, 7194
    ]

    # Load BFM from H5
    h5_path = 'model2017-1_bfm_nomouth.h5'  # Replace with your file
    shape_mean, faces = load_bfm_from_h5(h5_path)

    if shape_mean is not None:
        # Save full mesh with colored landmarks
        save_bfm_as_ply(shape_mean, faces, landmark_indices,
                        'bfm_with_colored_landmarks.ply')

        # Save just the 68 landmark points
        save_landmarks_only_ply(shape_mean, landmark_indices,
                                'landmarks_68_points.ply')

        # Also save a simple ASCII version for debugging
        num_vertices = shape_mean.size // 3
        vertices = shape_mean.reshape(-1, 3)

        with open('bfm_simple.ply', 'w') as f:
            f.write("ply\n")
            f.write("format ascii 1.0\n")
            f.write(f"element vertex {num_vertices}\n")
            f.write("property float x\n")
            f.write("property float y\n")
            f.write("property float z\n")
            f.write("end_header\n")

            for i in range(num_vertices):
                f.write(f"{vertices[i,0]} {vertices[i,1]} {vertices[i,2]}\n")

        print("Created three PLY files:")
        print("1. bfm_with_colored_landmarks.ply - Full mesh with landmarks highlighted")
        print("2. landmarks_68_points.ply - Just the 68 landmark points")
        print("3. bfm_simple.ply - Simple ASCII format for debugging")