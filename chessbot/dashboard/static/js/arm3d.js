// 3D view of the arm with three.js: the URDF with its meshes, and the board where config.py puts it.
// The solid arm mirrors the real joints, the orange ghost shows the goal sent to the motors: under its own
// weight the real arm stays below it (sag). Everything is in the arm base frame: metres, z up.
// The view is drawn again only when something changes

import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import URDFLoader from "urdf-loader";

const REAL = new THREE.MeshStandardMaterial({ color: 0xc9d1d9, roughness: 0.6 });
// Drawn over the real arm, so that a goal a few millimetres away shows as an orange fringe
const GHOST = new THREE.MeshBasicMaterial({ color: 0xf0b429, transparent: true, opacity: 0.25, depthTest: false, depthWrite: false });

function loadRobot(url) {
  // The URDF, once all its meshes are loaded
  return new Promise((resolve, reject) => {
    const manager = new THREE.LoadingManager();
    let robot = null;
    new URDFLoader(manager).load(url, (loaded) => { robot = loaded; }, undefined, reject);
    manager.onLoad = () => resolve(robot);
  });
}

function paint(robot, material) {
  // The loader gives each mesh a material of its own
  robot.traverse((child) => { if (child.isMesh) child.material = material; });
}

function boardMesh({ centre, angle, square }) {
  // The board as a plane with its squares and their names drawn on a canvas, a1 dark
  const pixels = 64;
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = 8 * pixels;
  const context = canvas.getContext("2d");
  context.font = "14px sans-serif";
  for (let file = 0; file < 8; file++) {
    for (let rank = 0; rank < 8; rank++) {
      const dark = (file + rank) % 2 === 0;
      const x = file * pixels, y = (7 - rank) * pixels;  // rank 8 at the top of the canvas, +y on the plane
      context.fillStyle = dark ? "#8796a8" : "#dde3ea";
      context.fillRect(x, y, pixels, pixels);
      context.fillStyle = dark ? "#dde3ea" : "#8796a8";
      context.fillText("abcdefgh"[file] + (rank + 1), x + 4, y + pixels - 6);
    }
  }
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  const mesh = new THREE.Mesh(new THREE.PlaneGeometry(8 * square, 8 * square), new THREE.MeshBasicMaterial({ map: texture }));
  mesh.position.set(centre[0], centre[1], -0.0005);  // just under the base, which stands on the board
  mesh.rotation.z = angle;
  return mesh;
}

export class ArmView {

  constructor(element, model) {
    this.element = element;
    this.renderer = new THREE.WebGLRenderer({ antialias: true });
    this.renderer.setPixelRatio(window.devicePixelRatio);
    element.appendChild(this.renderer.domElement);

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x1f2630);
    this.scene.add(new THREE.HemisphereLight(0xffffff, 0x444444, 2));
    const light = new THREE.DirectionalLight(0xffffff, 2);
    light.position.set(0.5, -0.5, 1);
    this.scene.add(light);
    this.scene.add(boardMesh(model.board));
    const ground = new THREE.GridHelper(1, 20, 0x3a4350, 0x2a313c);  // the table, 5 cm squares
    ground.rotation.x = Math.PI / 2;  // in the xy plane
    ground.position.z = -0.001;
    this.scene.add(ground);

    // Red dot: the point the model was asked to reach on the last square
    this.target = new THREE.Mesh(new THREE.SphereGeometry(0.003), new THREE.MeshBasicMaterial({ color: 0xf85149, depthTest: false }));
    this.target.renderOrder = 2;  // over the gripper, where it is
    this.target.visible = false;
    this.scene.add(this.target);

    // Looking from the corner of the board between rank 1 and file h, at the middle between the base and the
    // board, z up: the arm is seen from the side, where its sag shows
    const [cx, cy] = model.board.centre;
    const angle = model.board.angle;  // of the board's x axis (towards file h) in the arm frame
    const corner = [Math.cos(angle) + Math.sin(angle), Math.sin(angle) - Math.cos(angle)];  // towards h1
    this.camera = new THREE.PerspectiveCamera(40, 1, 0.01, 10);
    this.camera.up.set(0, 0, 1);
    this.camera.position.set(cx + 0.4 * corner[0], cy + 0.4 * corner[1], 0.4);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.target.set(cx / 2, cy / 2, 0.05);
    this.controls.addEventListener("change", () => this.render());
    this.controls.update();

    this.robots = {};  // real and goal, once loaded
    loadRobot(model.urdf).then((robot) => {
      const goal = robot.clone();
      paint(robot, REAL);
      paint(goal, GHOST);
      this.add("real", robot);
      this.add("goal", goal);
    });

    new ResizeObserver(() => this.resize()).observe(element);
    this.resize();
  }

  add(name, robot) {
    if (name === "goal") {
      robot.visible = false;  // until there is a goal
      robot.traverse((child) => { child.renderOrder = 1; });  // drawn after the real arm, over it
    }
    this.robots[name] = robot;
    this.scene.add(robot);
    this.render();
  }

  update(arm) {
    // Joint angles from /arm/state, URDF radians. Without them the real arm stays as it was, the goal is hidden
    for (const [name, angles] of [["real", arm.angles], ["goal", arm.goal]]) {
      const robot = this.robots[name];
      if (!robot) continue;
      if (name === "goal") robot.visible = !!angles;
      if (angles) for (const [joint, angle] of Object.entries(angles)) robot.setJointValue(joint, angle);
    }
    this.target.visible = !!arm.target;
    if (arm.target) this.target.position.fromArray(arm.target.nominal);
    this.render();
  }

  resize() {
    const width = this.element.clientWidth;
    const height = this.element.clientHeight;
    this.renderer.setSize(width, height);
    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
    this.render();
  }

  render() {
    this.renderer.render(this.scene, this.camera);
  }
}
