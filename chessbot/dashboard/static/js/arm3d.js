// 3D view of the arm with three.js, from the parts of its model and the board under it. The solid arm mirrors the
// real one, the orange ghost is the goal sent to the motors. Everything is in the board frame: metres, z up.
// The view is drawn again only when something changes

import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { STLLoader } from "three/addons/loaders/STLLoader.js";

const PLASTIC = new THREE.MeshStandardMaterial({ color: 0xc9d1d9, roughness: 0.6 });
const MOTOR = new THREE.MeshStandardMaterial({ color: 0x3a4350, roughness: 0.6 });
// Drawn over the real arm, so that a goal a few millimetres away shows as an orange fringe
const GHOST = new THREE.MeshBasicMaterial({ color: 0xf0b429, transparent: true, opacity: 0.25, depthTest: false, depthWrite: false });

function place(object, { pos, euler }) {
  object.position.fromArray(pos);
  object.rotation.set(...euler.map(THREE.MathUtils.degToRad), "XYZ");  // as MuJoCo's
}

async function loadMeshes(parts) {
  // {file: geometry}, the files are in millimetres
  const loader = new STLLoader();
  const files = new Set(parts.flatMap((part) => part.meshes.map((mesh) => mesh.file)));
  return Object.fromEntries(await Promise.all([...files].map(async (file) =>
    [file, (await loader.loadAsync(`/arm/meshes/${file}`)).scale(0.001, 0.001, 0.001)])));
}

class Arm {
  // The parts as nested groups, with an inner group that moves with the joint

  constructor(parts, geometries, ghost) {
    this.group = new THREE.Group();
    this.joints = [];
    const inner = [];
    for (const part of parts) {
      const frame = new THREE.Group();
      place(frame, part);
      (part.parent === null ? this.group : inner[part.parent]).add(frame);
      const moving = new THREE.Group();
      frame.add(moving);
      inner.push(moving);
      if (part.joint) this.joints.push({ ...part.joint, moving, axis: new THREE.Vector3(...part.joint.axis) });
      for (const mesh of part.meshes) {
        const object = new THREE.Mesh(geometries[mesh.file], ghost ? GHOST : mesh.motor ? MOTOR : PLASTIC);
        if (ghost) object.renderOrder = 1;  // over the real arm
        place(object, mesh);
        moving.add(object);
      }
    }
  }

  pose(values) {
    // The joints from /arm/state. The lift is null until the arm is homed
    for (const { name, ratio, slide, axis, moving } of this.joints) {
      const value = (values[name] ?? 0) * ratio;
      if (slide) moving.position.copy(axis).multiplyScalar(value);
      else moving.quaternion.setFromAxisAngle(axis, value);
    }
  }
}

function boardMesh(square) {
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
  return new THREE.Mesh(new THREE.PlaneGeometry(8 * square, 8 * square), new THREE.MeshBasicMaterial({ map: texture }));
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
    this.scene.add(boardMesh(model.square));
    const ground = new THREE.GridHelper(1, 20, 0x3a4350, 0x2a313c);  // 5 cm squares
    ground.rotation.x = Math.PI / 2;  // in the xy plane
    ground.position.z = -0.001;
    this.scene.add(ground);

    // Looking from the corner of the board between rank 1 and file h, with the arm on the other side
    this.camera = new THREE.PerspectiveCamera(40, 1, 0.01, 10);
    this.camera.up.set(0, 0, 1);
    this.camera.position.set(0.4, -0.4, 0.4);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.target.set(0, 0.03, 0.06);
    this.controls.addEventListener("change", () => this.render());
    this.controls.update();

    loadMeshes(model.parts).then((geometries) => {
      this.real = new Arm(model.parts, geometries, false);
      this.goal = new Arm(model.parts, geometries, true);
      this.goal.group.visible = false;  // until there is a goal
      for (const arm of [this.real, this.goal]) {
        arm.group.position.set(...model.position, 0);
        this.scene.add(arm.group);
      }
      this.render();
    });

    new ResizeObserver(() => this.resize()).observe(element);
    this.resize();
  }

  update(state) {
    // Without joints the real arm stays as it was. The ghost only shows when the arm is not at its goal
    if (!this.real) return;
    if (state.joints) this.real.pose(state.joints);
    const away = (name) => Math.abs(state.goal[name] - state.joints[name]) > (name === "lift" ? 0.001 : 0.02);  // metres, radians
    this.goal.group.visible = !!state.goal && !!state.joints && Object.keys(state.goal).some(away);
    if (state.goal) this.goal.pose(state.goal);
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
