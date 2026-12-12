# Snake Game Specification

## Overview
Create a browser-based Snake game using HTML, CSS, and JavaScript with no external runtime dependencies.

## Grid
- Display a square grid of 20 rows and 20 columns.
- The grid fits comfortably in desktop and narrow mobile viewports.
- Each grid cell is square and has a visible background border.
- The snake and food are rendered inside the grid.

## Initial State
- The snake starts in the center of the grid with a length of 3 cells.
- The initial movement direction is right.
- The starting score is 0.
- The starting speed level is 1.
- One food item is placed on a random empty cell.
- The game begins when the first valid Arrow key is pressed.

## Controls
- Arrow Up moves the snake up.
- Arrow Down moves the snake down.
- Arrow Left moves the snake left.
- Arrow Right moves the snake right.
- A direct 180-degree turn is ignored.
- Restart controls are a visible Restart button and Enter or Space after game over.
- Handled Arrow keys prevent page scrolling while the game is active.

## Snake Movement
- The snake moves at a fixed interval determined by the current speed.
- Each tick calculates a new head position from the current direction.
- The new head is compared against the snake body.
- Crossing the left wall moves the snake to the rightmost column at the same row.
- Crossing the right wall moves the snake to the leftmost column at the same row.
- Crossing the top wall moves the snake to the bottommost row at the same column.
- Crossing the bottom wall moves the snake to the topmost row at the same column.
- Normal movement removes the tail segment and adds the new head.
- When the new head reaches food:
  - Score increases by exactly 1.
  - Snake length increases by exactly 1.
  - The tail is retained.
  - A new food item is placed on a random empty cell.

## Speed Progression
- The base movement interval is 150 ms.
- Each 3 points increases the speed level by 1.
- Each speed increase reduces the interval by 15 ms.
- The minimum interval is 60 ms.
- Speed changes only at scores 3, 6, 9, and subsequent multiples of 3.
- The current speed level is displayed outside the grid.

## Food
- Food can appear only in a cell not occupied by the snake.
- Food is placed only after the previous food is eaten or during initialization.
- Food placement stops when no empty cells remain.

## Game Over
- Hitting the snake's own body ends the game.
- The scheduled movement timer stops immediately.
- A visible message explains the collision and provides a Restart button.
- Movement controls are ignored after game over until restart.

## Restart
Restart resets:
- Score to 0.
- Snake position and length to the initial state.
- Direction and pending direction to right.
- Speed level and interval to the initial values.
- Game-over state.
- Food to a random empty cell.

## Score Display
- Score is displayed outside the grid.
- The score updates immediately after food is eaten.
- A best-score value may be stored locally in the browser.

## Accessibility
- The game region has concise accessible labels.
- Status updates and game-over messages are announced through an ARIA live region.
- Controls are keyboard accessible.
- Buttons have visible focus styles.

## Technical Structure
- `index.html`: game markup and UI.
- `styles.css`: layout, grid, snake, food, and responsive presentation.
- `game.js`: state management, movement, rendering, collision detection, and timers.
- `spec.md`: this specification.
- `start-game.bat`: executable Windows launcher that opens the game in the default browser without requiring a server command.

## Acceptance Criteria
1. A 20 × 20 square grid is rendered.
2. Arrow keys move the snake and prevent direct reversal.
3. Food appears only in an empty grid cell.
4. Eating food increases both score and length by 1.
5. Score is displayed outside the grid.
6. Speed increases once at each multiple of 3 points.
7. Crossing a wall moves the snake to the opposite side of the grid without ending the game.
8. Self-collision ends the game.
9. Game-over text and a restart button are visible.
10. Restart restores all initial state.
11. The game has no external runtime dependencies.
12. The Windows executable launcher opens the game in the default browser.
