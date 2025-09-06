import pygame
import sys
import numpy as np
from enkf import EnsembleKalmanFilter
import matplotlib.pyplot as plt
from collections import deque
import random
from style import WHITE, BLACK, RED, GRAY, BLUE, YELLOW, FONT_SMALL, FONT_MEDIUM, FONT_LARGE

plt.ion()
fig, ax = plt.subplots()
error_line, = ax.plot([], [], 'r-')
ax.set_ylim(0, 5)
ax.set_xlim(0, 100)
ax.set_xlabel('Frame')
ax.set_ylabel('Prediction Error')
plt.title("Real-Time Prediction Error")

pygame.init()

GRID_SIZE = 10
CELL_SIZE = 60
WIDTH, HEIGHT = GRID_SIZE * CELL_SIZE, GRID_SIZE * CELL_SIZE
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("EnKF Game AI Predictor")

clock = pygame.time.Clock()
FPS = 10

coin_img = pygame.image.load("assets/dollar.png").convert_alpha()
coin_img = pygame.transform.scale(coin_img, (CELL_SIZE - 20, CELL_SIZE - 20))

enemy_img = pygame.image.load("assets/enemy.png").convert_alpha()
enemy_img = pygame.transform.scale(enemy_img, (CELL_SIZE - 10, CELL_SIZE - 10))


def update_error_graph(error_history):
    error_line.set_ydata(error_history)
    error_line.set_xdata(range(len(error_history)))
    ax.set_xlim(max(0, len(error_history) - 100), len(error_history))
    ax.set_ylim(0, max(1, max(error_history) + 1))
    fig.canvas.draw()
    fig.canvas.flush_events()


def noisy_observation(true_pos):
    noise = np.random.normal(0, 0.5, 2)
    return true_pos + noise


def generate_reward(player_pos, obstacles):
    while True:
        reward = (random.randint(0, GRID_SIZE - 1), random.randint(0, GRID_SIZE - 1))
        if reward not in obstacles and reward != tuple(player_pos):
            return reward


def show_start_screen():
    screen.fill(WHITE)
    title = FONT_LARGE.render("Welcome to EnKF Game AI Predictor!", True, BLACK)
    prompt = FONT_MEDIUM.render("Press [SPACE] to Start or [H] for Help", True, RED)
    screen.blit(title, (WIDTH // 2 - title.get_width() // 2, HEIGHT // 2 - 60))
    screen.blit(prompt, (WIDTH // 2 - prompt.get_width() // 2, HEIGHT // 2))
    pygame.display.flip()

    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit(); sys.exit()
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_SPACE:
                    return
                elif event.key == pygame.K_h:
                    show_help_screen()
                    return


def show_help_screen():
    screen.fill(WHITE)
    lines = [
        "How to Play:",
        "- Use arrow keys to move the BLUE player.",
        "- Collect the coin (yellow) to gain score.",
        "- Avoid the RED enemy (it chases you!).",
        "- EnKF (Ensemble Kalman Filter) predicts your position.",
        "- Toggle particles with [P].",
        "",
        "Controls:",
        "[Arrow keys] - Move",
        "[P] - Toggle particles",
        "[H] - Show Help",
        "[ESC] - Return to Start Screen",
        "",
        "Press [B] to go back."
    ]
    for i, line in enumerate(lines):
        style = FONT_MEDIUM if i in [0, 6] else FONT_SMALL
        text = style.render(line, True, BLACK)
        screen.blit(text, (40, 40 + i * 30))

    pygame.display.flip()

    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit(); sys.exit()
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_b:
                    show_start_screen()  # Go back to start screen when 'B' is pressed
                    return  # Exit this loop to return to the start screen


def draw_game(player_pos, reward_pos, noisy_pos, estimate, error, show_particles, enkf, score, toggle_message, toggle_timer, obstacles, enemy_pos):
    screen.fill(WHITE)

    for x in range(0, WIDTH, CELL_SIZE):
        pygame.draw.line(screen, BLACK, (x, 0), (x, HEIGHT))
    for y in range(0, HEIGHT, CELL_SIZE):
        pygame.draw.line(screen, BLACK, (0, y), (WIDTH, y))

    for ox, oy in obstacles:
        pygame.draw.rect(screen, BLACK, pygame.Rect(
            ox * CELL_SIZE, oy * CELL_SIZE, CELL_SIZE, CELL_SIZE
        ))

    screen.blit(coin_img, (reward_pos[0] * CELL_SIZE + 10, reward_pos[1] * CELL_SIZE + 10))

    pygame.draw.circle(screen, BLUE,
        (player_pos[0] * CELL_SIZE + CELL_SIZE // 2,
         player_pos[1] * CELL_SIZE + CELL_SIZE // 2),
        CELL_SIZE // 3)

    pygame.draw.circle(screen, YELLOW,
        (int(noisy_pos[0] * CELL_SIZE + CELL_SIZE // 2),
         int(noisy_pos[1] * CELL_SIZE + CELL_SIZE // 2)),
        CELL_SIZE // 4)

    if show_particles:
        for particle in enkf.get_ensemble():
            pygame.draw.circle(
                screen, GRAY,
                (int(particle[0] * CELL_SIZE + CELL_SIZE // 2),
                 int(particle[1] * CELL_SIZE + CELL_SIZE // 2)),
                CELL_SIZE // 8
            )

    pygame.draw.circle(screen, RED,
        (int(estimate[0] * CELL_SIZE + CELL_SIZE // 2),
         int(estimate[1] * CELL_SIZE + CELL_SIZE // 2)),
        CELL_SIZE // 4)

    screen.blit(enemy_img,
        (int(enemy_pos[0] * CELL_SIZE + 5),
         int(enemy_pos[1] * CELL_SIZE + 5)))

    error_text = FONT_SMALL.render(f"Prediction Error: {error:.2f}", True, RED)
    screen.blit(error_text, (10, 10))

    score_text = FONT_SMALL.render(f"Score: {score}", True, BLACK)
    screen.blit(score_text, (WIDTH - 120, 10))

    if toggle_timer > 0 and toggle_message:
        toggle_text = FONT_SMALL.render(toggle_message, True, RED)
        screen.blit(toggle_text, (10, 40))

    pygame.display.flip()


def countdown():
    # Countdown before game starts
    countdown_numbers = [3, 2, 1]
    for num in countdown_numbers:
        screen.fill(WHITE)
        countdown_text = FONT_LARGE.render(str(num), True, RED)
        screen.blit(countdown_text, (WIDTH // 2 - countdown_text.get_width() // 2, HEIGHT // 2))
        pygame.display.flip()
        pygame.time.wait(1000)


def run_game():
    player_pos = np.array([5, 5])
    score = 0
    enkf = EnsembleKalmanFilter(N=20, init_pos=player_pos.copy())
    show_particles = True
    toggle_message = ""
    toggle_timer = 0
    error_history = deque(maxlen=100)
    frame_count = 0
    enemy_pos = np.array([0.0, 0.0])

    obstacles = set()
    while len(obstacles) < 15:
        x, y = random.randint(0, GRID_SIZE - 1), random.randint(0, GRID_SIZE - 1)
        if (x, y) != (5, 5):
            obstacles.add((x, y))

    reward_pos = generate_reward(player_pos, obstacles)

    countdown()  # Start countdown

    while True:
        clock.tick(FPS)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_p:
                    show_particles = not show_particles
                    toggle_message = f"Particles: {'ON' if show_particles else 'OFF'}"
                    toggle_timer = FPS
                elif event.key == pygame.K_h:
                    show_help_screen()
                elif event.key == pygame.K_ESCAPE:
                    return

        keys = pygame.key.get_pressed()
        new_pos = player_pos.copy()
        if keys[pygame.K_LEFT]: new_pos[0] = max(0, new_pos[0] - 1)
        if keys[pygame.K_RIGHT]: new_pos[0] = min(GRID_SIZE - 1, new_pos[0] + 1)
        if keys[pygame.K_UP]: new_pos[1] = max(0, new_pos[1] - 1)
        if keys[pygame.K_DOWN]: new_pos[1] = min(GRID_SIZE - 1, new_pos[1] + 1)
        if tuple(new_pos) not in obstacles:
            player_pos[:] = new_pos

        if tuple(player_pos) == reward_pos:
            score += 1
            reward_pos = generate_reward(player_pos, obstacles)

        noisy_pos = noisy_observation(player_pos)
        enkf.predict()
        enkf.update(noisy_pos)
        estimate = enkf.estimate()
        error = np.linalg.norm(player_pos - estimate)
        error_history.append(error)

        direction = player_pos - enemy_pos
        magnitude = np.linalg.norm(direction)
        if magnitude != 0:
            direction /= magnitude
        enemy_speed = 0.1
        enemy_pos += direction * enemy_speed
        enemy_pos[0] = np.clip(enemy_pos[0], 0, GRID_SIZE - 1)
        enemy_pos[1] = np.clip(enemy_pos[1], 0, GRID_SIZE - 1)
 
        if np.linalg.norm(enemy_pos - player_pos) < 0.5:
            game_over_text = FONT_MEDIUM.render("Game Over!", True, RED)
            screen.blit(game_over_text, (WIDTH // 2 - 60, HEIGHT // 2))
            pygame.display.flip()
            pygame.time.wait(2000)
            return

        draw_game(player_pos, reward_pos, noisy_pos, estimate, error, show_particles,
                  enkf, score, toggle_message, toggle_timer, obstacles, enemy_pos)

        if toggle_timer > 0:
            toggle_timer -= 1
        if frame_count % 2 == 0:
            update_error_graph(error_history)
        frame_count += 1


# MAIN LOOP
while True:
    show_start_screen()
    run_game()
