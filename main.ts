// rubiks-cube-solver-01 entry: a multi-view two-phase solver.
//
// The search machinery is Herbert Kociemba's two-phase algorithm as cubejs 1.3.2 implements it, taken from the
// kit's house baseline (cube.mjs and twophase.mjs beside this file, MIT, see LICENSE and NOTICE). What this
// entry adds is the driver: where the house baseline takes the first solution of at most 22 moves from one view
// of the cube, this driver searches six views of every cube -- the cube in three whole-cube rotations (the
// phase-1 subgroup <U, D, R2, F2, L2, B2> riding on the U/D, R/L and F/B axes in turn) times the cube and its
// inverse -- and keeps the shortest solution any view finds, first by a first-solution pass, then by
// node-budgeted improvement rounds that only accept strictly shorter solutions.
//
// Deterministic: every budget below is a node count, never a clock reading; nothing here reads the time, the
// environment (beyond the harness's input/output directories) or any randomness, so two executions on the same
// set write the same bytes.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { Cube, FACES, moveName } from './cube.mjs';
import { initTables, solve } from './twophase.mjs';

// ------------------------------------------------------------ whole-cube rotations (the three phase-1 axes)

// Each facelet gets a 3D position and an outward normal from the net in cube.mjs's header (x: L-, R+; y: D-, U+;
// z: B-, F+). A whole-cube rotation permutes facelets by rotating positions and normals, and permutes the face
// names by where the centres land; a state read through that permutation and relabelled is the same physical
// cube described in the rotated frame, and a solution found there maps back by renaming each move's face
// through the inverse permutation. Both rotations below were checked against the checker: solutions mapped
// back solve the original cube.
function faceletCoord(j) {
  const face = (j / 9) | 0;
  const r = ((j % 9) / 3) | 0;
  const c = j % 3;
  switch (FACES[face]) {
    case 'U': return [[c - 1, 1, r - 1], [0, 1, 0]];
    case 'D': return [[c - 1, -1, 1 - r], [0, -1, 0]];
    case 'F': return [[c - 1, 1 - r, 1], [0, 0, 1]];
    case 'B': return [[1 - c, 1 - r, -1], [0, 0, -1]];
    case 'R': return [[1, 1 - r, 1 - c], [1, 0, 0]];
    case 'L': return [[-1, 1 - r, c - 1], [-1, 0, 0]];
  }
}

const COORDS = Array.from({ length: 54 }, (_, j) => faceletCoord(j));
const COORD_INDEX = new Map(COORDS.map((cn, j) => [cn[0].join(',') + '|' + cn[1].join(','), j]));

function makeRotation(rot) {
  const fwd = new Array(54);
  for (let k = 0; k < 54; k++) {
    const [p, n] = COORDS[k];
    fwd[k] = COORD_INDEX.get(rot(p).join(',') + '|' + rot(n).join(','));
  }
  const piInv = new Array(54);
  for (let k = 0; k < 54; k++) piInv[fwd[k]] = k;
  const sigma = {};
  for (let fi = 0; fi < 6; fi++) sigma[FACES[fi]] = FACES[(fwd[9 * fi + 4] / 9) | 0];
  const invSigma = {};
  for (const f of FACES) invSigma[sigma[f]] = f;
  return { piInv, sigma, invSigma };
}

const ROTATIONS = [
  null, // the U/D axis, as drawn
  makeRotation(([x, y, z]) => [y, -x, z]), // U -> R: the phase-1 axis rides on R/L
  makeRotation(([x, y, z]) => [x, -z, y]), // U -> F: the phase-1 axis rides on F/B
];

function rotateState(facelets, rot) {
  let out = '';
  for (let j = 0; j < 54; j++) out += rot.sigma[facelets[rot.piInv[j]]];
  return out;
}

function mapBackMoves(moves, rot) {
  return moves.map((m) => FACES.indexOf(rot.invSigma[FACES[(m / 3) | 0]]) * 3 + (m % 3));
}

// ------------------------------------------------------------ the inverse cube

/** The inverse state: solving it and inverting the move string solves the original cube. */
function inverseCube(c) {
  const inv = new Cube();
  for (let i = 0; i < 8; i++) inv.cp[c.cp[i]] = i;
  for (let i = 0; i < 8; i++) inv.co[i] = (3 - c.co[inv.cp[i]]) % 3;
  for (let i = 0; i < 12; i++) inv.ep[c.ep[i]] = i;
  for (let i = 0; i < 12; i++) inv.eo[i] = c.eo[inv.ep[i]];
  return inv;
}

function invertMoves(moves) {
  return moves.slice().reverse().map((m) => {
    const p = m % 3;
    return m - p + (p === 1 ? 1 : p === 0 ? 2 : 0);
  });
}

// ------------------------------------------------------------ the per-cube search

// Node budgets. The set is worked in two sweeps: every cube first gets a first-solution pass in all six views
// (cheap, and it guarantees every cube an answer), then improvement rounds run round-major across the set --
// round 0 for every cube, then round 1, and so on -- under one shared node cap, so a hard early cube cannot
// starve the later ones and the whole set's work is bounded no matter what the draw holds.
const IMPROVE_ROUNDS = [400000, 1500000, 2500000];
const SET_IMPROVE_CAP = 100000000;
let improveSpent = 0;

function buildViews(facelets) {
  const views = [];
  for (const rot of ROTATIONS) {
    const c = rot ? Cube.fromFacelets(rotateState(facelets, rot)) : Cube.fromFacelets(facelets);
    if (c === null) continue;
    const unrot = rot ? (mv) => mapBackMoves(mv, rot) : (mv) => mv;
    views.push({ cube: c, unmap: unrot });
    views.push({ cube: inverseCube(c), unmap: (mv) => unrot(invertMoves(mv)) });
  }
  return views;
}

function firstPass(views) {
  let best = null;
  for (const v of views) {
    const r = solve(v.cube, { maxLength: 22, first: true });
    if (r.moves && (!best || r.moves.length < best.length)) best = v.unmap(r.moves);
    if (best && best.length <= 15) break;
  }
  return best;
}

function improveRound(state, round) {
  if (!state.best || state.best.length <= 15) return;
  if (round === IMPROVE_ROUNDS.length - 1 && state.best.length < 19) return;
  for (const v of state.views) {
    if (state.best.length <= 15 || improveSpent >= SET_IMPROVE_CAP) return;
    const r = solve(v.cube, { maxLength: state.best.length - 1, nodes: IMPROVE_ROUNDS[round], first: false });
    improveSpent += r.nodes;
    if (r.moves && r.moves.length < state.best.length) state.best = v.unmap(r.moves);
  }
}

// ------------------------------------------------------------ the run

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
initTables();
const states = [];
for (const id of readdirSync(I).sort()) {
  const facelets = readFileSync(join(I, id, 'cube.txt'), 'utf8').trim();
  const cube = Cube.fromFacelets(facelets);
  const state = { id, views: [], best: null };
  if (cube !== null) {
    state.views = buildViews(facelets);
    state.best = firstPass(state.views);
  }
  states.push(state);
}
for (let round = 0; round < IMPROVE_ROUNDS.length; round++) {
  for (const state of states) improveRound(state, round);
}
for (const state of states) {
  mkdirSync(join(O, state.id), { recursive: true });
  writeFileSync(join(O, state.id, 'solution.txt'), (state.best ?? []).map(moveName).join(' ') + '\n');
}
