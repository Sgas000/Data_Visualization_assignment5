import open3d as o3d
import numpy as np

mesh = o3d.io.read_triangle_mesh("beach_ball.obj")
print("=== Stage 1: Original Mesh ===")
print(f"Vertices: {len(mesh.vertices)}")
print(f"Triangles: {len(mesh.triangles)}")
print(f"Has color: {mesh.has_vertex_colors()}")
print(f"Has normals: {mesh.has_vertex_normals()}")
o3d.visualization.draw_geometries([mesh], window_name="Stage 1: Original Mesh")

pcd = mesh.sample_points_uniformly(number_of_points=5000)
print("\n=== Stage 2: Point Cloud ===")
print(f"Vertices: {len(pcd.points)}")
print(f"Has color: {pcd.has_colors()}")
o3d.visualization.draw_geometries([pcd], window_name="Stage 2: Point Cloud")

mesh_poisson, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=8)
bbox = pcd.get_axis_aligned_bounding_box()
mesh_poisson_crop = mesh_poisson.crop(bbox)
print("\n=== Stage 3: Poisson Mesh ===")
print(f"Vertices: {len(mesh_poisson_crop.vertices)}")
print(f"Triangles: {len(mesh_poisson_crop.triangles)}")
print(f"Has color: {mesh_poisson_crop.has_vertex_colors()}")
o3d.visualization.draw_geometries([mesh_poisson_crop], window_name="Stage 3: Poisson Mesh")

voxel_size = 0.05
voxel_grid = o3d.geometry.VoxelGrid.create_from_point_cloud(pcd, voxel_size=voxel_size)
print("\n=== Stage 4: Voxelization ===")
print(f"Voxel centers: {len(voxel_grid.get_voxels())}")
o3d.visualization.draw_geometries([voxel_grid], window_name="Stage 4: Voxel Grid")

plane = o3d.geometry.TriangleMesh.create_box(width=1.5, height=0.02, depth=1.5)
plane.paint_uniform_color([0.7, 0.7, 0.7])
plane.translate([0, -0.01, 0])
print("\n=== Stage 5: Plane ===")
o3d.visualization.draw_geometries([mesh_poisson_crop, plane], window_name="Stage 5: Plane")

bbox_plane = o3d.geometry.AxisAlignedBoundingBox(min_bound=[-np.inf, -np.inf, -np.inf],
                                                 max_bound=[np.inf, 0, np.inf])
mesh_clipped = mesh_poisson_crop.crop(bbox_plane)
print("\n=== Stage 6: Clipped Mesh ===")
print(f"Vertices: {len(mesh_clipped.vertices)}")
print(f"Triangles: {len(mesh_clipped.triangles)}")
print(f"Has color: {mesh_clipped.has_vertex_colors()}")
print(f"Has normals: {mesh_clipped.has_vertex_normals()}")
o3d.visualization.draw_geometries([mesh_clipped, plane], window_name="Stage 6: Clipped Mesh")

mesh_clipped.vertex_colors = o3d.utility.Vector3dVector(
    np.array([[x / max(np.array(mesh_clipped.vertices)[:,0]) , 0, 1-(x / max(np.array(mesh_clipped.vertices)[:,0]))] 
              for x in np.array(mesh_clipped.vertices)[:,0]])
)

vertices = np.array(mesh_clipped.vertices)
min_x_idx = np.argmin(vertices[:, 0])
max_x_idx = np.argmax(vertices[:, 0])
min_point = vertices[min_x_idx]
max_point = vertices[max_x_idx]

sphere_min = o3d.geometry.TriangleMesh.create_sphere(radius=0.02)
sphere_min.paint_uniform_color([1, 0, 0])
sphere_min.translate(min_point)

sphere_max = o3d.geometry.TriangleMesh.create_sphere(radius=0.02)
sphere_max.paint_uniform_color([0, 1, 0])
sphere_max.translate(max_point)

print("\n=== Stage 7: Color and Extremes ===")
print(f"Minimum X: {min_point}")
print(f"Maximum X: {max_point}")
o3d.visualization.draw_geometries([mesh_clipped, sphere_min, sphere_max], window_name="Stage 7: Color and Extremes")
