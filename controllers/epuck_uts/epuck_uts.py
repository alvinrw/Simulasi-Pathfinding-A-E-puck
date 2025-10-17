from controller import Supervisor
import math
import heapq
import numpy as np
import cv2 # ⚠️ Pastikan library opencv-python sudah terinstal

# --- PARAMETER UTAMA ---
TIME_STEP = 32
STEP_SPEED = 0.015 
MAX_MOVE_SPEED = STEP_SPEED * 1 
Y_LEVEL = 0.03
ROBOT_RADIUS = 0.037  # Radius robot e-puck

# --- PARAMETER VISUALISASI ---
WORLD_SCALE = 100           # Pixels per meter
MAP_COLOR = (255, 255, 255) # White (B, G, R)
ROBOT_COLOR = (0, 0, 255)   # Red
OBSTACLE_COLOR = (255, 0, 0) # Blue
START_COLOR = (0, 255, 0)   # Green
GOAL_COLOR = (0, 255, 255)  # Yellow
PATH_COLOR = (128, 128, 128) # Gray
EXPLORED_COLOR = (200, 200, 255) # Light blue for explored nodes

supervisor = Supervisor()
supervisor.step(TIME_STEP) 

# === Fungsi utilitas ===
def distance(a, b):
    """Menghitung jarak Euclidean 2D."""
    return math.sqrt((a[0]-b[0])**2 + (a[1]-b[1])**2)

def point_in_rectangle(point, rect_center, rect_size):
    """Cek apakah point berada dalam rectangle."""
    px, py = point
    rx, ry = rect_center
    w, h = rect_size
    return (rx - w/2 <= px <= rx + w/2) and (ry - h/2 <= py <= ry + h/2)

def circle_rectangle_collision(circle_center, circle_radius, rect_center, rect_size):
    """Cek collision antara circle dan rectangle."""
    # Find the closest point on the rectangle to the circle
    rx, ry = rect_center
    w, h = rect_size
    
    closest_x = max(rx - w/2, min(circle_center[0], rx + w/2))
    closest_y = max(ry - h/2, min(circle_center[1], ry + h/2))
    
    # Calculate distance between circle center and closest point
    distance_x = circle_center[0] - closest_x
    distance_y = circle_center[1] - closest_y
    
    # If distance is less than circle radius, collision occurred
    return (distance_x * distance_x + distance_y * distance_y) <= (circle_radius * circle_radius)

# === Continuous A* pathfinding ===
def continuous_astar(start, goal, obstacles, robot_radius=ROBOT_RADIUS):
    """
    Mencari jalur terpendek dari start ke goal menggunakan algoritma A* continuous.
    Input: start/goal (tuple (x,y)), obstacles (list of ((x,y), (w,h))).
    Output: list of points (x,y) atau None.
    """
    
    def heuristic(a, b):
        """Euclidean distance heuristic."""
        return distance(a, b)
    
    def get_neighbors(node, step_size=0.1):
        """Generate neighbors in 8 directions."""
        neighbors = []
        for dx in [-step_size, 0, step_size]:
            for dy in [-step_size, 0, step_size]:
                if dx == 0 and dy == 0:
                    continue
                neighbor = (node[0] + dx, node[1] + dy)
                
                # Skip jika collision dengan obstacle
                collision = False
                for obstacle_pos, obstacle_size in obstacles:
                    if circle_rectangle_collision(neighbor, robot_radius, obstacle_pos, obstacle_size):
                        collision = True
                        break
                
                if not collision:
                    neighbors.append(neighbor)
        return neighbors

    open_set = []
    heapq.heappush(open_set, (0, start))
    came_from = {}
    g_score = {start: 0}
    f_score = {start: heuristic(start, goal)}
    explored_nodes = set([start])  # Untuk visualisasi

    while open_set:
        _, current = heapq.heappop(open_set)
        
        # Cek jika sudah mencapai goal (dengan toleransi)
        if distance(current, goal) < robot_radius * 2:
            path = []
            while current in came_from:
                path.append(current)
                current = came_from[current]
            path.reverse()
            return path, explored_nodes

        neighbors = get_neighbors(current)
        for neighbor in neighbors:
            tentative_g = g_score[current] + distance(current, neighbor)
            
            if neighbor not in g_score or tentative_g < g_score[neighbor]:
                came_from[neighbor] = current
                g_score[neighbor] = tentative_g
                f_score[neighbor] = tentative_g + heuristic(neighbor, goal)
                heapq.heappush(open_set, (f_score[neighbor], neighbor))
                explored_nodes.add(neighbor)

    return None, explored_nodes

# === Ambil posisi node ===
def get_pos_3d(name):
    """Mengambil posisi 3D (X, Y, Z) dari node Webots berdasarkan nama DEF."""
    node = supervisor.getFromDef(name)
    if node is None:
        raise RuntimeError(f"❌ Node '{name}' tidak ditemukan! Pastikan nama DEF sudah benar.")
    pos = node.getField("translation")
    if pos is None:
        raise RuntimeError(f"❌ Node '{name}' tidak punya field 'translation'!")
    return pos.getSFVec3f()

# === Ambil ukuran kardus ===
def get_box_size(name):
    """Mengambil ukuran kardus berdasarkan nama DEF."""
    node = supervisor.getFromDef(name)
    if node is None:
        return (0.2, 0.2)  # Default size
    
    size_field = node.getField("size")
    if size_field:
        size = size_field.getSFVec3f()
        return (size[0], size[1])  # Width and height (X and Y)
    return (0.2, 0.2)  # Default size

# === FUNGSI VISUALISASI MAP TOP-DOWN 2D DENGAN KOORDINAT REAL ===
def visualize_map_real(start_pos, goal_pos, obstacles_pos, path=None, robot_pos=None, explored_nodes=None):
    """
    Visualisasi map dengan koordinat dunia real (meter)
    start_pos, goal_pos, robot_pos: tuple (x, y) dalam meter
    obstacles_pos: list of tuples ((x, y), (width, height)) dalam meter
    path: list of points (x,y)
    explored_nodes: set of explored nodes for visualization
    """
    
    # 1. Tentukan Batas Dunia Real (dalam meter)
    all_x = [start_pos[0], goal_pos[0]]
    all_y = [start_pos[1], goal_pos[1]]
    
    for pos, size in obstacles_pos:
        all_x.append(pos[0])
        all_y.append(pos[1])
    
    # Tambahkan batas default jika tidak ada obstacle
    if not obstacles_pos:
        all_x.extend([-3, 3])
        all_y.extend([-3, 3])
    
    min_x = min(all_x)
    max_x = max(all_x)
    min_y = min(all_y)
    max_y = max(all_y)
    
    # Tambahkan padding untuk estetika (dalam meter)
    padding = 1.0
    min_x -= padding
    max_x += padding
    min_y -= padding
    max_y += padding
    
    # Hitung lebar dan tinggi map dalam meter
    map_width_m = max_x - min_x
    map_height_m = max_y - min_y
    
    # Hitung ukuran gambar (pixels)
    map_width_px = int(map_width_m * WORLD_SCALE)
    map_height_px = int(map_height_m * WORLD_SCALE)
    
    # Inisialisasi gambar putih
    map_img = np.full((map_height_px, map_width_px, 3), MAP_COLOR, dtype=np.uint8)
    
    # Fungsi bantu untuk konversi koordinat dunia ke pixel
    def world_to_pixel(world_coord):
        wx, wy = world_coord
        px = int((wx - min_x) * WORLD_SCALE)
        py = int((wy - min_y) * WORLD_SCALE)
        return (px, py)

    # 2. Gambar Explored Nodes (jika ada)
    if explored_nodes:
        for node in explored_nodes:
            node_px = world_to_pixel(node)
            cv2.circle(map_img, node_px, 1, EXPLORED_COLOR, -1)

    # 3. Gambar Obstacles (BIRU)
    for (pos, size) in obstacles_pos:
        wx, wy = pos[0], pos[1]  # Koordinat X, Y dunia
        width, height = size
        
        # Hitung pojok kiri atas dan kanan bawah obstacle
        left = wx - width/2
        right = wx + width/2
        top = wy - height/2
        bottom = wy + height/2
        
        # Konversi ke pixel
        top_left = world_to_pixel((left, top))
        bottom_right = world_to_pixel((right, bottom))
        
        # Gambar rectangle obstacle
        cv2.rectangle(map_img, top_left, bottom_right, OBSTACLE_COLOR, -1)
        
    # 4. Gambar Path (ABU-ABU)
    if path:
        for i in range(len(path) - 1):
            p1 = world_to_pixel(path[i])
            p2 = world_to_pixel(path[i+1])
            cv2.line(map_img, p1, p2, PATH_COLOR, thickness=3)

    # 5. Gambar Titik Penting
    radius = int(WORLD_SCALE * 0.1)  # Radius dalam pixel

    # Start (HIJAU) - koordinat dunia
    start_world = (start_pos[0], start_pos[1])
    start_px = world_to_pixel(start_world)
    cv2.circle(map_img, start_px, radius, START_COLOR, -1)
    
    # Goal (KUNING) - koordinat dunia
    goal_world = (goal_pos[0], goal_pos[1])
    goal_px = world_to_pixel(goal_world)
    cv2.circle(map_img, goal_px, radius, GOAL_COLOR, -1)
    
    # Robot (MERAH) - koordinat dunia
    if robot_pos:
        robot_world = (robot_pos[0], robot_pos[1])
        robot_px = world_to_pixel(robot_world)
        cv2.circle(map_img, robot_px, radius, ROBOT_COLOR, -1)
        
        # Gambar radius robot
        cv2.circle(map_img, robot_px, int(ROBOT_RADIUS * WORLD_SCALE), ROBOT_COLOR, 2)

    # 6. Tambahkan Teks Koordinat REAL
    text_color = (0, 0, 0) # Black
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.4
    thickness = 1
    
    def add_label_real(img, world_coord, color, label):
        px, py = world_to_pixel(world_coord)
        text = f"{label}({world_coord[0]:.1f},{world_coord[1]:.1f})"
        cv2.putText(img, text, (px - 30, py - 10), font, font_scale, color, thickness, cv2.LINE_AA)
        
    add_label_real(map_img, start_world, START_COLOR, "S:")
    add_label_real(map_img, goal_world, GOAL_COLOR, "G:")
    if robot_pos:
        robot_world = (robot_pos[0], robot_pos[1])
        add_label_real(map_img, robot_world, ROBOT_COLOR, "R:")

    # 7. Tambahkan skala grid (garis bantu setiap 1 meter)
    grid_color = (200, 200, 200)  # Abu-abu muda
    for x in range(int(min_x), int(max_x) + 1):
        px = world_to_pixel((x, min_y))[0]
        cv2.line(map_img, (px, 0), (px, map_height_px), grid_color, 1)
    
    for y in range(int(min_y), int(max_y) + 1):
        py = world_to_pixel((min_x, y))[1]
        cv2.line(map_img, (0, py), (map_width_px, py), grid_color, 1)

    # 8. Tampilkan Gambar
    cv2.imshow("Continuous A* Pathfinding (Real World Coordinates - XY Plane)", map_img)
    cv2.waitKey(1) # Tunggu 1ms untuk update display

# --- SETUP ROBOT ---
robot_node = supervisor.getFromDef("epuck")
if robot_node is None:
    raise RuntimeError("❌ Robot 'epuck' tidak ditemukan! Pastikan DEF nama robot adalah 'epuck'.")

robot_field = robot_node.getField("translation")
if robot_field is None:
    raise RuntimeError("❌ Robot tidak punya field translation!")

# --- AMBIL POSISI START (ROBOT SEKARANG) ---
start_pos = robot_field.getSFVec3f()
start_xy = (start_pos[0], start_pos[1])
print(f"\n📍 START (Robot): ({start_xy[0]:.3f}, {start_xy[1]:.3f})")

# --- AMBIL POSISI GOAL (CHECKPOINT) ---
try:
    goal_pos_3d = get_pos_3d("GOAL")
    goal_xy = (goal_pos_3d[0], goal_pos_3d[1])
    print(f"🎯 GOAL (Checkpoint): ({goal_xy[0]:.3f}, {goal_xy[1]:.3f})")
except RuntimeError as e:
    print(e)

# === AMBIL POSISI DAN UKURAN HALANGAN (KARDUS) ===
obstacles_pos = []
for i in range(1, 8):
    node_name = f"kardus{i}"
    node = supervisor.getFromDef(node_name)
    
    if node is None:
        continue
    
    try:
        pos = node.getField("translation").getSFVec3f()
        size = get_box_size(node_name)
        obstacles_pos.append(((pos[0], pos[1]), size))
        print(f"   📦 Kardus {i}: pos=({pos[0]:.3f}, {pos[1]:.3f}), size=({size[0]:.3f}, {size[1]:.3f})")
    except Exception as e:
        print(f"⚠️ Gagal memproses kardus {i}: {e}")

print(f"\n✅ Total halangan terdeteksi: {len(obstacles_pos)}\n")

# === VISUALISASI AWAL SEBELUM PATHFINDING ===
print("🔄 Menjalankan Continuous A* Pathfinding...")
visualize_map_real(start_xy, goal_xy, obstacles_pos, None, start_xy)

# === JALANKAN CONTINUOUS A* ===
full_path, explored_nodes = continuous_astar(start_xy, goal_xy, obstacles_pos)

if full_path is None:
    # ⚠️ Visualisasi map dengan explored nodes
    visualize_map_real(start_xy, goal_xy, obstacles_pos, None, start_xy, explored_nodes)
    print("\n❌ TIDAK MENEMUKAN JALUR KE GOAL!")
    print("   Coba perbesar ukuran robot radius atau kurangi obstacle buffer")
    cv2.waitKey(0)  # Tunggu sampai user menekan tombol
    while True:
        supervisor.step(TIME_STEP)
        continue

print(f"\n✅ Jalur ditemukan! Panjang: {len(full_path)} waypoints")
print(f"   Jarak total: {sum(distance(full_path[i], full_path[i+1]) for i in range(len(full_path)-1)):.2f} meter")
print(f"   Beberapa waypoint: {full_path[:min(5, len(full_path))]} -> ... -> {full_path[-min(5, len(full_path)):]}\n")

# === VISUALISASI JALUR YANG DITEMUKAN (SEBELUM ROBOT BERGERAK) ===
print("📊 Menampilkan visualisasi path yang ditemukan...")
visualize_map_real(start_xy, goal_xy, obstacles_pos, full_path, start_xy, explored_nodes)
cv2.waitKey(2000)  # Tampilkan selama 2 detik sebelum robot mulai bergerak

# === LOOP SIMULASI ===
current_index = 0
print("🤖 Memulai pergerakan robot...")
while supervisor.step(TIME_STEP) != -1:
    
    # Cek apakah jalur sudah habis
    if not full_path or current_index >= len(full_path):
        print("✅ ROBOT MENCAPAI GOAL!")
        break

    target_point = full_path[current_index]
    current_pos = robot_field.getSFVec3f()
    current_xy = (current_pos[0], current_pos[1])
    
    target_x, target_y = target_point
    current_x, current_y = current_xy
    
    dx = target_x - current_x
    dy = target_y - current_y
    dist = math.sqrt(dx*dx + dy*dy)

    # Cek apakah sudah dekat dengan target waypoint berikutnya
    if dist < 0.05:  # Toleransi 5cm
        current_index += 1
        if current_index >= len(full_path):
            continue
    
    # Gerak ke target
    step_length = min(MAX_MOVE_SPEED, dist) 
    if dist > 0:
        step_x = (dx / dist) * step_length
        step_y = (dy / dist) * step_length
    else:
        step_x = 0
        step_y = 0
    
    new_pos = [current_x + step_x, current_y + step_y, current_pos[2]]
    robot_field.setSFVec3f(new_pos)

    # Atur rotasi robot
    if dist > 0.01:  # Hanya atur rotasi jika bergerak cukup jauh
        angle = math.atan2(dy, dx)
        rotation_field = robot_node.getField("rotation")
        if rotation_field:
            rotation_field.setSFRotation([0, 0, 1, angle])  # Rotasi pada sumbu Z
            
    # === UPDATE VISUALISASI SETIAP LANGKAH ===
    visualize_map_real(start_xy, goal_xy, obstacles_pos, full_path, new_pos)

print("🎉 Simulasi selesai!")
cv2.waitKey(0)  # Tunggu sampai user menekan tombol sebelum menutup