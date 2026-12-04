"use strict";

const GRID_SIZE = 20;
const INITIAL_SPEED = 150;
const SPEED_STEP = 15;
const MIN_SPEED = 60;

const gridElement = document.getElementById("grid");
const scoreElement = document.getElementById("score");
const bestScoreElement = document.getElementById("best-score");
const speedElement = document.getElementById("speed");
const statusElement = document.getElementById("status");
const restartButton = document.getElementById("restart");

let snake;
let direction;
let pendingDirection;
let food;
let score;
let speedLevel;
let tickInterval;
let gameOver;
let gameStarted;
let timerId;

const cells = [];

function createGrid() {
  gridElement.replaceChildren();
  cells.length = 0;

  for (let row = 0; row < GRID_SIZE; row += 1) {
    for (let column = 0; column < GRID_SIZE; column += 1) {
      const cell = document.createElement("div");
      cell.className = "cell";
      cell.setAttribute("aria-hidden", "true");
      gridElement.appendChild(cell);
      cells.push(cell);
    }
  }
}

function getCellIndex(position) {
  return position.row * GRID_SIZE + position.column;
}

function isSamePosition(first, second) {
  return first.row === second.row && first.column === second.column;
}

function generateFood() {
  const occupied = new Set(snake.map(getCellIndex));
  const emptyCells = [];

  for (let row = 0; row < GRID_SIZE; row += 1) {
    for (let column = 0; column < GRID_SIZE; column += 1) {
      const position = { row, column };
      if (!occupied.has(getCellIndex(position))) {
        emptyCells.push(position);
      }
    }
  }

  if (emptyCells.length === 0) {
    food = null;
    endGame("You filled the grid!");
    return;
  }

  food = emptyCells[Math.floor(Math.random() * emptyCells.length)];
}

function render() {
  cells.forEach((cell) => {
    cell.className = "cell";
  });

  snake.forEach((position, index) => {
    const cell = cells[getCellIndex(position)];
    cell.classList.add("snake");
    if (index === 0) {
      cell.classList.add("snake-head");
    }
  });

  if (food) {
    cells[getCellIndex(food)].classList.add("food");
  }

  scoreElement.textContent = String(score);
  speedElement.textContent = String(speedLevel);
}

function isOppositeDirection(nextDirection) {
  return (
    (direction.row + nextDirection.row === 0 &&
      direction.column + nextDirection.column === 0)
  );
}

function setDirection(nextDirection) {
  if (gameOver) return;

  if (isOppositeDirection(nextDirection)) return;

  if (!gameStarted) {
    gameStarted = true;
    statusElement.textContent = "Game in progress";
  }

  pendingDirection = nextDirection;
}

function calculateSpeed() {
  const newLevel = 1 + Math.floor(score / 3);

  if (newLevel !== speedLevel) {
    speedLevel = newLevel;
    tickInterval = Math.max(MIN_SPEED, INITIAL_SPEED - (speedLevel - 1) * SPEED_STEP);
    restartTimer();
  }
}

function wrapPosition(position) {
  return {
    row: ((position.row % GRID_SIZE) + GRID_SIZE) % GRID_SIZE,
    column: ((position.column % GRID_SIZE) + GRID_SIZE) % GRID_SIZE,
  };
}

function move() {
  if (gameOver) return;

  direction = pendingDirection;
  const head = snake[0];
  const nextHead = wrapPosition({
    row: head.row + direction.row,
    column: head.column + direction.column,
  });

  const ateFood = food && isSamePosition(nextHead, food);
  const bodyToCheck = ateFood ? snake : snake.slice(0, -1);
  const hitSelf = bodyToCheck.some((segment) => isSamePosition(segment, nextHead));

  if (hitSelf) {
    endGame("You hit yourself!");
    return;
  }

  snake.unshift(nextHead);

  if (ateFood) {
    score += 1;

    const bestScore = Math.max(score, Number(localStorage.getItem("snakeBestScore") || 0));
    localStorage.setItem("snakeBestScore", String(bestScore));
    bestScoreElement.textContent = String(bestScore);

    calculateSpeed();
    generateFood();
  } else {
    snake.pop();
  }

  render();
}

function restartTimer() {
  if (timerId) {
    window.clearInterval(timerId);
  }

  if (!gameOver && gameStarted) {
    timerId = window.setInterval(move, tickInterval);
  }
}

function endGame(message) {
  gameOver = true;
  gameStarted = false;

  if (timerId) {
    window.clearInterval(timerId);
    timerId = null;
  }

  statusElement.textContent = `${message} Final score: ${score}.`;
  statusElement.classList.add("game-over");
  restartButton.hidden = false;
  restartButton.focus();
}

function resetGame() {
  if (timerId) {
    window.clearInterval(timerId);
  }

  snake = [
    { row: 10, column: 10 },
    { row: 10, column: 9 },
    { row: 10, column: 8 },
  ];
  direction = { row: 0, column: 1 };
  pendingDirection = { row: 0, column: 1 };
  food = null;
  score = 0;
  speedLevel = 1;
  tickInterval = INITIAL_SPEED;
  gameOver = false;
  gameStarted = false;
  timerId = null;

  statusElement.textContent = "Press an arrow key to start";
  statusElement.classList.remove("game-over");
  restartButton.hidden = true;

  const bestScore = Number(localStorage.getItem("snakeBestScore") || 0);
  bestScoreElement.textContent = String(bestScore);

  generateFood();
  render();
}

const directionByKey = {
  ArrowUp: { row: -1, column: 0 },
  ArrowDown: { row: 1, column: 0 },
  ArrowLeft: { row: 0, column: -1 },
  ArrowRight: { row: 0, column: 1 },
};

document.addEventListener("keydown", (event) => {
  if (directionByKey[event.key]) {
    event.preventDefault();
    setDirection(directionByKey[event.key]);

    if (gameStarted && !timerId) {
      restartTimer();
    }
  }

  if (gameOver && (event.key === "Enter" || event.key === " ")) {
    event.preventDefault();
    resetGame();
  }
});

restartButton.addEventListener("click", resetGame);

createGrid();
resetGame();
