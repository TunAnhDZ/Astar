import matplotlib.pyplot as plt
import matplotlib.animation as animation
import numpy as np
import heapq

# 1. Cấu hình bản đồ
ROWS, COLS = 9, 12
START = (4, 0)
GOAL = (4, 11)

# Danh sách vật cản (đúng theo hình ảnh bạn gửi)
OBSTACLES = [
    (1, 1), (1, 2), (1, 3), (1, 4), (1, 5),
    (2, 4), (2, 5), (2, 6), (2, 7), (2, 8),
    (3, 8), (4, 8), (5, 8),
    (6, 4), (6, 5), (6, 6), (6, 7), (6, 8),
    (7, 1), (7, 2), (7, 3), (7, 4), (7, 5)
]

def heuristic(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])

# 2. Thuật toán A* biến chỉnh để lưu lại lịch sử (History)
def a_star_generator(start, goal, obstacles):
    # Khởi tạo lại các biến mỗi khi generator được gọi (phục vụ việc lặp lại)
    open_list = []
    heapq.heappush(open_list, (0, start))
    came_from = {}
    g_score = {start: 0}
    explored = set()
    frontier = {start}

    while open_list:
        current = heapq.heappop(open_list)[1]
        
        if current == goal:
            path = []
            temp_curr = current
            while temp_curr in came_from:
                path.append(temp_curr)
                temp_curr = came_from[temp_curr]
            path.append(start)
            final_path = path[::-1]
            
            # --- ĐOẠN QUAN TRỌNG ĐỂ TẠO ĐỘ TRỄ ---
            # Sau khi tìm thấy đường, chúng ta yield kết quả này nhiều lần
            # để animation "dừng hình" ở kết quả cuối cùng trong một khoảng thời gian.
            for _ in range(30): # 30 frames tương đương khoảng 1.5 giây nếu interval=50
                yield explored, frontier, final_path, True
            return

        explored.add(current)
        if current in frontier:
            frontier.remove(current)

        for dx, dy in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
            neighbor = (current[0] + dx, current[1] + dy)
            if 0 <= neighbor[0] < ROWS and 0 <= neighbor[1] < COLS:
                if neighbor in obstacles or neighbor in explored:
                    continue
                
                tentative_g_score = g_score[current] + 1
                if neighbor not in g_score or tentative_g_score < g_score[neighbor]:
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g_score
                    f = tentative_g_score + abs(neighbor[0]-goal[0]) + abs(neighbor[1]-goal[1])
                    heapq.heappush(open_list, (f, neighbor))
                    frontier.add(neighbor)
        
        # Trả về trạng thái hiện tại để vẽ animation
        yield explored, frontier, [], False

# 3. Thiết lập giao diện vẽ
fig, ax = plt.subplots(figsize=(10, 7))

def update(data):
    explored, frontier, path, finished = data
    ax.clear()
    
    # Vẽ lưới và vật cản
    for r in range(ROWS):
        for c in range(COLS):
            color = "white"
            if (r, c) in OBSTACLES: color = "#333333" # Vật cản
            elif (r, c) == START: color = "yellow"
            elif (r, c) == GOAL: color = "orange"
            elif (r, c) in path: color = "red" # Đường đi cuối cùng
            elif (r, c) in explored: color = "#ADD8E6" # Đã duyệt (xanh nhạt)
            elif (r, c) in frontier: color = "#90EE90" # Đang chờ duyệt (xanh lá nhạt)
            
            ax.add_patch(plt.Rectangle((c, ROWS-r-1), 1, 1, color=color, ec="black"))

    # Ghi chữ S và G
    ax.text(START[1]+0.3, ROWS-START[0]-0.7, 'S', fontsize=15, weight='bold')
    ax.text(GOAL[1]+0.3, ROWS-GOAL[0]-0.7, 'G', fontsize=15, weight='bold')
    
    ax.set_xlim(0, COLS)
    ax.set_ylim(0, ROWS)
    ax.set_aspect('equal')
    ax.set_title("A* Algorithm Animation")
    ax.axis('off')

# Chạy animation
ani = animation.FuncAnimation(
    fig, update, 
    frames=lambda: a_star_generator(START, GOAL, OBSTACLES), 
    repeat=True, 
    repeat_delay=1000, 
    interval=50, 
    save_count=200,
    cache_frame_data=False
)
plt.show()
