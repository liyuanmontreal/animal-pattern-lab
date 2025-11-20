import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

# =========================
# 基础工具
# =========================

def laplacian(Z):
    """简单 4 邻域拉普拉斯算子，用于反应–扩散模型。"""
    return (
        -4 * Z
        + np.roll(Z, (0, -1), (0, 1))
        + np.roll(Z, (0, 1), (0, 1))
        + np.roll(Z, (-1, 0), (0, 1))
        + np.roll(Z, (1, 0), (0, 1))
    )

rng_global = np.random.default_rng(0)


# =========================
# 1. Turing / PDE 相关模型
# =========================

def pattern_turing(n=200, steps=1500, Du=0.16, Dv=0.08, F=0.060, k=0.062, seed=0):
    """
    Gray–Scott 反应–扩散模型：猫/鱼/蛇花纹的核心 PDE。
    """
    rng = np.random.default_rng(seed)
    U = np.ones((n, n), float)
    V = np.zeros((n, n), float)

    # 中心扰动 + 少量噪声
    r = n // 10
    U[n//2-r:n//2+r, n//2-r:n//2+r] = 0.50
    V[n//2-r:n//2+r, n//2-r:n//2+r] = 0.25
    U += 0.01 * rng.normal(size=(n, n))
    V += 0.01 * rng.normal(size=(n, n))

    for _ in range(steps):
        Lu = laplacian(U)
        Lv = laplacian(V)
        dU = Du * Lu - U * V * V + F * (1 - U)
        dV = Dv * Lv + U * V * V - (F + k) * V
        U += dU
        V += dV
        U = np.clip(U, 0, 1)
        V = np.clip(V, 0, 1)
    return V


def pattern_flow_guided_turing(n=200, steps=1200, flow_strength=0.3, flow_freq=4, seed=0):
    """
    流场引导的 Turing 模式：模拟沿肌肉/流线弯曲的条纹（如部分鱼/马/斑马躯干）。
    简化做法：先生成 Turing，再通过坐标扭曲模拟“流场”。
    """
    base = pattern_turing(n=n, steps=steps, seed=seed)
    Y, X = np.indices((n, n))
    Xn = X / n
    Yn = Y / n

    # 流场：x 方向位置受 y 的正弦扰动
    Xw = X + flow_strength * n * np.sin(2 * np.pi * flow_freq * Yn)
    Xw = np.mod(Xw, n - 1)

    # 最近邻采样
    X0 = Xw.astype(int)
    warped = base[Y, X0]
    return warped


def pattern_snake_from_turing(n=80, steps=800, stretch_factor=3, seed=0):
    """
    蛇：先在短体上生成 Turing 模式，再沿一方向拉长。
    """
    base = pattern_turing(n=n, steps=steps, seed=seed)
    stretched = np.repeat(base, stretch_factor, axis=0)
    return stretched


# =========================
# 2. 拼布/斑块类模型（狗、海豹等）
# =========================

def pattern_patchwork_dog(n=200, num=25, small=False, seed=0):
    """
    狗/奶牛/海豹样的“色素岛 + 白底”拼布模型。
    """
    rng = np.random.default_rng(seed)
    img = np.zeros((n, n), float)
    Y, X = np.indices((n, n))
    for _ in range(num):
        y, x = rng.integers(0, n, 2)
        if small:
            r = rng.integers(max(3, n//40), max(4, n//18))
        else:
            r = rng.integers(max(5, n//20), max(6, n//7))
        mask = (X-x)**2 + (Y-y)**2 <= r*r
        img[mask] = 1
    return img


# =========================
# 3. 条纹 / 周期类模型（斑马、鸟等）
# =========================

def pattern_zebra(n=200, stripes=16, noise_level=0.05, seed=0):
    """
    斑马/马条纹：单向周期条纹 + 少量噪声。
    """
    rng = np.random.default_rng(seed)
    x = np.linspace(0, np.pi * stripes, n)
    base = (np.sin(x) > 0).astype(float)
    img = np.tile(base, (n, 1))
    noise = rng.normal(0, noise_level, size=(n, n))
    img = np.clip(img + noise, 0, 1)
    return img


def pattern_bird_stripes(n=200, bands=10):
    """
    鸟类羽毛横纹：另一方向的周期条纹。
    """
    y = np.linspace(0, np.pi * bands, n)
    base = (np.sin(y) > 0).astype(float)
    img = np.tile(base[:, None], (1, n))
    return img


# =========================
# 4. 眼斑 / 对称类（蝴蝶）
# =========================

def pattern_butterfly_eyespots(n=200, spots=4, seed=1):
    """
    蝴蝶眼斑：若干高斯斑点 + 左右镜像。
    """
    rng = np.random.default_rng(seed)
    img = np.zeros((n, n))
    Y, X = np.indices((n, n))
    for _ in range(spots):
        y = rng.integers(n//4, 3*n//4)
        x = rng.integers(n//4, 3*n//4)
        sigma = rng.integers(max(4, n//20), max(5, n//8))
        img += np.exp(-((X-x)**2 + (Y-y)**2)/(2*sigma**2))
    img = (img + img[:, ::-1]) / 2  # 左右对称
    img /= img.max() + 1e-8
    return img


# =========================
# 5. Voronoi / 多边形类（龟壳、长颈鹿）
# =========================

def voronoi_indices(n, points):
    """
    简单 Voronoi：返回每个像素最近的点的 index。
    points: (m, 2) array of (y, x)
    """
    Y, X = np.indices((n, n))
    # (m, n, n) 距离
    dy = Y[None, :, :] - points[:, 0][:, None, None]
    dx = X[None, :, :] - points[:, 1][:, None, None]
    dist2 = dy**2 + dx**2
    idx = np.argmin(dist2, axis=0)
    return idx


def pattern_turtle_shell(n=200, cells=25, seed=0):
    """
    乌龟壳：圆形背壳上的 Voronoi 板块。
    """
    rng = np.random.default_rng(seed)
    # 随机壳板中心
    points = rng.integers(n//6, 5*n//6, size=(cells, 2))
    idx = voronoi_indices(n, points)

    # 每块随机灰度
    vals = rng.uniform(0.3, 1.0, size=cells)
    img = vals[idx]

    # 圆形 mask 模拟背壳轮廓
    Y, X = np.indices((n, n))
    cy, cx = n/2, n/2
    mask = (X-cx)**2 + (Y-cy)**2 <= (0.45*n)**2
    shell = np.zeros_like(img)
    shell[mask] = img[mask]
    return shell


def pattern_giraffe(n=200, cells=50, border_strength=0.7, seed=0):
    """
    长颈鹿花纹：Poisson-Voronoi + 边界高亮。
    """
    rng = np.random.default_rng(seed)
    points = rng.integers(0, n, size=(cells, 2))
    idx = voronoi_indices(n, points)
    vals = rng.uniform(0.4, 1.0, size=cells)
    img = vals[idx]

    # 边界处降低亮度，形成“深色细网格”
    Y, X = np.indices((n, n))
    #edge = np.zeros_like(img)
    edge = np.zeros_like(img, dtype=bool)
    for dy, dx in [(1,0),(-1,0),(0,1),(0,-1)]:
        nei = idx[np.clip(Y+dy,0,n-1), np.clip(X+dx,0,n-1)]
        edge |= (nei != idx)
        
    img[edge] *= (1.0 - border_strength)
    return img


# =========================
# 6. 生长前沿 / 分形（珊瑚、菌落）
# =========================

def pattern_coral_like(n=200, steps=6, seed=0):
    """
    珊瑚/菌落风格：扩散平均 + 阈值分支。
    """
    rng = np.random.default_rng(seed)
    img = rng.random((n, n))
    for _ in range(max(1, steps)):
        img = (img +
               np.roll(img, 1, 0) + np.roll(img, -1, 0) +
               np.roll(img, 1, 1) + np.roll(img, -1, 1)) / 5.0
        thr = img.mean()
        img = (img > thr).astype(float)
    return img


def pattern_dla_fungi(n=200, walkers=2000, seed=0):
    """
    简易 DLA（扩散限制聚集）：真菌/霉菌分形生长。
    为了保持性能，默认 walkers 不宜太大。
    """
    rng = np.random.default_rng(seed)
    grid = np.zeros((n, n), dtype=bool)
    # 初始种子在中心
    grid[n//2, n//2] = True

    for _ in range(walkers):
        # 从边界随机起点
        side = rng.integers(4)
        if side == 0:
            x, y = rng.integers(0, n), 0
        elif side == 1:
            x, y = rng.integers(0, n), n-1
        elif side == 2:
            x, y = 0, rng.integers(0, n)
        else:
            x, y = n-1, rng.integers(0, n)

        for _ in range(2000):  # 最长步数
            # 若邻居有粒子则黏上
            xs = [x, x+1, x-1, x, x]
            ys = [y, y, y, y+1, y-1]
            for xx, yy in zip(xs, ys):
                if 0 <= xx < n and 0 <= yy < n and grid[yy, xx]:
                    grid[y, x] = True
                    break
            if grid[y, x]:
                break

            # 随机游走一步
            direction = rng.integers(4)
            if direction == 0:
                x += 1
            elif direction == 1:
                x -= 1
            elif direction == 2:
                y += 1
            else:
                y -= 1
            if not (0 <= x < n and 0 <= y < n):
                break

    return grid.astype(float)


# =========================
# 7. 壳纹 / 螺旋（贝壳）
# =========================

def pattern_shell_ca_unwrapped(steps=200, width=200, rule=30):
    """
    1D 元胞自动机（如 rule 30），展开为 2D（壳纹展开图）。
    """
    state = np.zeros(width, dtype=int)
    state[width // 2] = 1
    out = np.zeros((steps, width), dtype=float)

    for t in range(steps):
        out[t] = state
        left = np.roll(state, 1)
        right = np.roll(state, -1)
        pattern = (left << 2) | (state << 1) | right
        # rule 30 = 00011110(2) = 30
        new_state = np.zeros_like(state)
        for mask in range(8):
            bit = (rule >> mask) & 1
            new_state[pattern == mask] = bit
        state = new_state
    return out


def pattern_shell_spiral(n=300, steps=200, rule=30):
    """
    简化贝壳螺旋纹：先生成 1D CA 展开图，再映射到极坐标螺旋。
    """
    ca = pattern_shell_ca_unwrapped(steps=steps, width=steps, rule=rule)

    # 极坐标网格
    Y, X = np.indices((n, n))
    cx, cy = n/2, n/2
    dx = X - cx
    dy = Y - cy
    r = np.sqrt(dx*dx + dy*dy)
    theta = np.arctan2(dy, dx)
    theta = (theta + 2*np.pi) % (2*np.pi)

    # 对数螺旋映射：索引行列
    r_norm = r / (r.max() + 1e-8)
    t_norm = theta / (2*np.pi)

    i = (r_norm * (steps - 1)).astype(int)
    j = (t_norm * (steps - 1)).astype(int)
    img = ca[np.clip(i, 0, steps-1), np.clip(j, 0, steps-1)]
    return img


# =========================
# 8. 干涉/结构色（乌贼 / 结构条纹）
# =========================

def pattern_interference_stripes(n=200, periods=12):
    """
    薄膜干涉风格条纹：模拟结构色的明暗变化。
    """
    Y, X = np.indices((n, n))
    d = (X + 0.5*Y) / n  # 厚度渐变
    img = np.sin(2 * np.pi * periods * d) ** 2
    return img


# =========================
# 9. 层叠色素鱼纹（荧光鱼简化版）
# =========================

def pattern_layered_fish(n=200, steps=1000, seed=0):
    """
    层叠色素风格：Turing 花纹 + 垂直亮带 + 轻微高光。
    """
    base = pattern_turing(n=n, steps=steps, seed=seed)
    Y, X = np.indices((n, n))
    Yn = Y / n
    # 垂直亮带（类似黑底上的荧光条）
    band = np.exp(-((Yn - 0.4) ** 2) / 0.01) + np.exp(-((Yn - 0.7) ** 2) / 0.01)
    img = 0.6 * base + 0.4 * band
    img = img / (img.max() + 1e-8)
    return img


# =========================
# 10. 章鱼动态皮肤快照（增强版）
# =========================

def pattern_octopus_snapshot(n=200, waves=5, seed=0):
    """
    章鱼/墨鱼皮肤的动态波纹快照：行进波 + 局部亮斑 + 噪声。
    """
    rng = np.random.default_rng(seed)
    Y, X = np.indices((n, n))
    Xn = X / n
    Yn = Y / n

    img = 0.5 * (1 + np.sin(2 * np.pi * (waves * Xn + 0.3 * Yn)))
    img += 0.3 * np.exp(-((Xn-0.5)**2 + (Yn-0.3)**2)/0.02)
    img += 0.15 * rng.normal(0, 0.3, size=(n, n))
    img = np.clip(img, 0, 1)
    return img


# =========================
# Streamlit UI
# =========================

st.set_page_config(page_title="Animal Pattern", layout="wide")
st.title("Animal Pattern Generate")

st.markdown(
"Choose a pattern generation mechanism, adjust the parameters, and observe the **“generation system”** behind the patterns of different animals."
    "\n\n"
"These patterns are not strict biological simulations, but rather **mathematical/geometric toy models**,"
"Used to represent the typical structures of patterns on cats, dogs, fish, snakes, butterflies, birds, turtle shells, giraffes, seashells, corals, colonies, octopuses, etc."
)

pattern_name = st.selectbox(
    " Choose a pattern type",
    [
        "Cat/Fish core (Turing PDE)",
        "Flow-guided Turing (curved stripes)",
        "Zebra stripes",
        "Bird feather stripes",
        "Dog patchwork",
        "Seal spots",
        "Snake bands",
        "Butterfly eyespots",
        "Turtle shell plates (Voronoi)",
        "Giraffe patches (Voronoi hybrid)",
        "Coral-like branches",
        "Fungal DLA colony",
        "Spiral shell pattern (CA + spiral)",
        "Interference stripes (structural)",
        "Layered fish pattern",
        "Octopus skin snapshot",
    ],
)

col_left, col_right = st.columns([1, 2])

with col_left:
    st.subheader("Parameters")

    size = st.slider("Grid size (n × n)", 80, 300, 200, step=20)
    seed = st.slider("Random seed", 0, 999, 0)

    extra = {}

    # 通用：Turing/Flow/Coral/DLA 等需要 steps
    if pattern_name in [
        "Cat/Fish core (Turing PDE)",
        "Flow-guided Turing (curved stripes)",
        "Snake bands",
        "Coral-like branches",
        "Layered fish pattern",
    ]:
        steps = st.slider("Iterations / steps", 200, 4000, 1500, step=100)
        extra["steps"] = steps

    if pattern_name == "Zebra stripes":
        stripes = st.slider("Stripe density", 4, 40, 16, step=2)
        noise = st.slider("Noise level", 0.0, 0.2, 0.05, step=0.01)
        extra["stripes"] = stripes
        extra["noise"] = noise

    if pattern_name in ["Dog patchwork", "Seal spots"]:
        num = st.slider("Number of patches/spots", 5, 80, 25, step=5)
        extra["num"] = num

    if pattern_name == "Butterfly eyespots":
        spots = st.slider("Number of eyespots", 1, 8, 4, step=1)
        extra["spots"] = spots

    if pattern_name == "Bird feather stripes":
        bands = st.slider("Number of bands", 2, 30, 10, step=1)
        extra["bands"] = bands

    if pattern_name == "Turtle shell plates (Voronoi)":
        cells = st.slider("Number of plates", 6, 60, 25, step=2)
        extra["cells"] = cells

    if pattern_name == "Giraffe patches (Voronoi hybrid)":
        cells = st.slider("Number of patches", 10, 100, 50, step=5)
        border_strength = st.slider("Border darkening", 0.1, 0.9, 0.7, step=0.05)
        extra["cells"] = cells
        extra["border"] = border_strength

    if pattern_name == "Fungal DLA colony":
        walkers = st.slider("Number of walkers (higher = denser)", 500, 8000, 2500, step=500)
        extra["walkers"] = walkers

    if pattern_name == "Spiral shell pattern (CA + spiral)":
        steps_ca = st.slider("CA steps / shell growth steps", 50, 400, 200, step=25)
        rule = st.slider("CA rule (e.g. 30, 90, 110)", 0, 255, 30, step=1)
        extra["steps_ca"] = steps_ca
        extra["rule"] = rule

    if pattern_name == "Interference stripes (structural)":
        periods = st.slider("Number of bright/dark periods", 4, 40, 12, step=1)
        extra["periods"] = periods

    if pattern_name == "Octopus skin snapshot":
        waves = st.slider("Wave frequency", 2, 20, 5, step=1)
        extra["waves"] = waves

with col_right:
    st.subheader("Generated pattern")

    # 生成对应图案
    if pattern_name == "Cat/Fish core (Turing PDE)":
        img = pattern_turing(
            n=size,
            steps=extra["steps"],
            seed=seed,
        )
    elif pattern_name == "Flow-guided Turing (curved stripes)":
        img = pattern_flow_guided_turing(
            n=size,
            steps=extra["steps"],
            flow_strength=0.3,
            flow_freq=4,
            seed=seed,
        )
    elif pattern_name == "Zebra stripes":
        img = pattern_zebra(
            n=size,
            stripes=extra["stripes"],
            noise_level=extra["noise"],
            seed=seed,
        )
    elif pattern_name == "Bird feather stripes":
        img = pattern_bird_stripes(
            n=size,
            bands=extra["bands"],
        )
    elif pattern_name == "Dog patchwork":
        img = pattern_patchwork_dog(
            n=size,
            num=extra["num"],
            small=False,
            seed=seed,
        )
    elif pattern_name == "Seal spots":
        img = pattern_patchwork_dog(
            n=size,
            num=extra["num"],
            small=True,
            seed=seed,
        )
    elif pattern_name == "Snake bands":
        base_n = max(40, size // 3)
        img = pattern_snake_from_turing(
            n=base_n,
            steps=extra["steps"],
            stretch_factor=3,
            seed=seed,
        )
    elif pattern_name == "Butterfly eyespots":
        img = pattern_butterfly_eyespots(
            n=size,
            spots=extra["spots"],
            seed=seed,
        )
    elif pattern_name == "Turtle shell plates (Voronoi)":
        img = pattern_turtle_shell(
            n=size,
            cells=extra["cells"],
            seed=seed,
        )
    elif pattern_name == "Giraffe patches (Voronoi hybrid)":
        img = pattern_giraffe(
            n=size,
            cells=extra["cells"],
            border_strength=extra["border"],
            seed=seed,
        )
    elif pattern_name == "Coral-like branches":
        img = pattern_coral_like(
            n=size,
            steps=extra["steps"] // 400,
            seed=seed,
        )
    elif pattern_name == "Fungal DLA colony":
        img = pattern_dla_fungi(
            n=size,
            walkers=extra["walkers"],
            seed=seed,
        )
    elif pattern_name == "Spiral shell pattern (CA + spiral)":
        img = pattern_shell_spiral(
            n=size,
            steps=extra["steps_ca"],
            rule=extra["rule"],
        )
    elif pattern_name == "Interference stripes (structural)":
        img = pattern_interference_stripes(
            n=size,
            periods=extra["periods"],
        )
    elif pattern_name == "Layered fish pattern":
        img = pattern_layered_fish(
            n=size,
            steps=extra["steps"],
            seed=seed,
        )
    elif pattern_name == "Octopus skin snapshot":
        img = pattern_octopus_snapshot(
            n=size,
            waves=extra["waves"],
            seed=seed,
        )
    else:
        img = np.zeros((size, size))

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.imshow(img)        # 不指定 cmap，使用默认
    ax.axis("off")
    ax.set_title(pattern_name)
    st.pyplot(fig)

    st.caption(
        # "每一种花纹都对应一种简化的生成机制："
        # "Turing/PDE（猫鱼蛇）、拼布/迁移缺失（狗海豹）、"
        # "Voronoi 壳板（龟壳长颈鹿）、边界信号与对称（蝴蝶）、"
        # "周期结构（斑马、鸟）、生长前沿/分形（珊瑚、真菌）、"
        # "螺旋生长+CA（贝壳）、干涉条纹（结构色）、"
        # "以及神经控制的动态图案（章鱼）。"

    "Each pattern corresponds to a simplified generation mechanism:"
"Turing/PDE (cat, fish, snake), patchwork/migrating missing (dog, seal),"
"Voronoi shell plates (turtle shell, giraffe), boundary signals and symmetry (butterfly),"
"Periodic structures (zebra, bird), growth front/fractals (coral, fungus),"
"Spiral growth + CA (shell), interference fringes (structural color),"
"And neurally controlled dynamic patterns (octopus)."
    )
