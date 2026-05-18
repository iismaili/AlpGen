import nibabel as nib
import numpy as np
from skimage import measure
from stl import mesh

def extract_stl_from_nifti(nii_path, stl_path, target_label=2):
    img = nib.load(nii_path)
    data = img.get_fdata()
    
    if not np.any(data == target_label):
        print(f"Label {target_label} not found. Searching for any positive label.")
        if np.any(data > 0):
            target_label = np.max(data)
        else:
            print("No segmentation labels found > 0.")
            return False
            
    binary_mask = (data == target_label).astype(np.uint8)
    
    verts, faces, normals, values = measure.marching_cubes(binary_mask, level=0.5)
    
    stl_mesh = mesh.Mesh(np.zeros(faces.shape[0], dtype=mesh.Mesh.dtype))
    for i, f in enumerate(faces):
        for j in range(3):
            stl_mesh.vectors[i][j] = verts[f[j],:]
            
    stl_mesh.save(stl_path)
    return True
