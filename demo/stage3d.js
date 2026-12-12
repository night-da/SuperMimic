import * as THREE from "three";
import { STLLoader } from "./vendor/STLLoader.js";

const MESH_BODIES = [
  "pelvis",
  "left_hip_pitch_link", "left_hip_roll_link", "left_hip_yaw_link",
  "left_knee_link", "left_ankle_pitch_link", "left_ankle_roll_link",
  "right_hip_pitch_link", "right_hip_roll_link", "right_hip_yaw_link",
  "right_knee_link", "right_ankle_pitch_link", "right_ankle_roll_link",
  "waist_roll_link", "torso_link",
  "left_shoulder_pitch_link", "left_shoulder_roll_link",
  "left_shoulder_yaw_link", "left_elbow_link",
  "right_shoulder_pitch_link", "right_shoulder_roll_link",
  "right_shoulder_yaw_link", "right_elbow_link", "head_link",
];

const GHOST_STYLE = {
  goal: {
    color: 0x8e8e93,
    opacity: 0.36,
    roughness: 0.68,
    depthOrder: 1,
    colorOrder: 2,
  },
  world: {
    color: 0x569ee8,
    opacity: 0.54,
    roughness: 0.45,
    depthOrder: 3,
    colorOrder: 4,
  },
};

function createStudioEnvironment(renderer) {
  const pmrem = new THREE.PMREMGenerator(renderer);
  const envScene = new THREE.Scene();
  envScene.background = new THREE.Color(0xf1f3f6);

  const ceiling = new THREE.Mesh(
    new THREE.PlaneGeometry(14, 14),
    new THREE.MeshBasicMaterial({ color: 0xffffff, side: THREE.DoubleSide }),
  );
  ceiling.position.set(0, 6, 0);
  ceiling.rotation.x = Math.PI / 2;
  envScene.add(ceiling);

  const softboxLeft = new THREE.Mesh(
    new THREE.PlaneGeometry(8, 5),
    new THREE.MeshBasicMaterial({ color: 0xffffff, side: THREE.DoubleSide }),
  );
  softboxLeft.position.set(-6, 3, 3);
  softboxLeft.lookAt(0, 0.5, 0);
  envScene.add(softboxLeft);

  const softboxRim = new THREE.Mesh(
    new THREE.PlaneGeometry(7, 4),
    new THREE.MeshBasicMaterial({ color: 0xdceaff, side: THREE.DoubleSide }),
  );
  softboxRim.position.set(5, 2.5, -5);
  softboxRim.lookAt(0, 0.5, 0);
  envScene.add(softboxRim);

  const envFloor = new THREE.Mesh(
    new THREE.PlaneGeometry(18, 18),
    new THREE.MeshBasicMaterial({ color: 0xd8dce2, side: THREE.DoubleSide }),
  );
  envFloor.position.set(0, -3, 0);
  envFloor.rotation.x = -Math.PI / 2;
  envScene.add(envFloor);

  const texture = pmrem.fromScene(envScene, 0.04).texture;
  pmrem.dispose();
  return texture;
}

function createSolidMaterial() {
  return new THREE.MeshStandardMaterial({
    color: 0xdddde3,
    roughness: 0.45,
    metalness: 0.04,
  });
}

function createGhostMaterial(style) {
  return new THREE.MeshStandardMaterial({
    color: style.color,
    transparent: true,
    opacity: style.opacity,
    depthWrite: false,
    depthTest: true,
    polygonOffset: true,
    polygonOffsetFactor: -1,
    polygonOffsetUnits: -1,
    roughness: style.roughness,
    metalness: 0.02,
  });
}

function createDepthPrePassMaterial() {
  return new THREE.MeshBasicMaterial({
    transparent: true,
    colorWrite: false,
    depthWrite: true,
    depthTest: true,
    polygonOffset: true,
    polygonOffsetFactor: -1,
    polygonOffsetUnits: -1,
  });
}

function createRadialGridMesh() {
  const uniforms = {
    uCenter: { value: new THREE.Vector2(0, 0) },
    uCellSize: { value: 0.5 },
    uColor: { value: new THREE.Color(0x6e6e73) },
  };
  const material = new THREE.ShaderMaterial({
    uniforms,
    transparent: true,
    depthWrite: false,
    vertexShader: `
      varying vec3 vWorldPos;
      void main() {
        vec4 wp = modelMatrix * vec4(position, 1.0);
        vWorldPos = wp.xyz;
        gl_Position = projectionMatrix * viewMatrix * wp;
      }
    `,
    fragmentShader: `
      uniform vec2 uCenter;
      uniform float uCellSize;
      uniform vec3 uColor;
      varying vec3 vWorldPos;

      float gridLine(vec2 coord, float scale, float width) {
        vec2 p = coord / scale;
        vec2 grid = abs(fract(p - 0.5) - 0.5) / max(fwidth(p), vec2(0.0001));
        float d = min(grid.x, grid.y);
        return 1.0 - clamp((d - width) / 1.25, 0.0, 1.0);
      }

      void main() {
        float minor = gridLine(vWorldPos.xy, uCellSize, 0.25);
        float major = gridLine(vWorldPos.xy, uCellSize * 2.0, 0.45);
        float line = max(minor * 0.48, major);
        float dist = length(vWorldPos.xy - uCenter);
        float radialFade = 1.0 - smoothstep(1.0, 4.4, dist);
        float alpha = line * radialFade * 0.17;
        if (alpha < 0.002) discard;
        gl_FragColor = vec4(uColor, alpha);
      }
    `,
  });
  const mesh = new THREE.Mesh(new THREE.PlaneGeometry(36, 36), material);
  mesh.position.z = 0.0005;
  mesh.renderOrder = -2;
  return { mesh, uniforms };
}

function createContactShadowMesh() {
  const size = 128;
  const c = document.createElement("canvas");
  c.width = size;
  c.height = size;
  const ctx = c.getContext("2d");
  const grad = ctx.createRadialGradient(size / 2, size / 2, 2, size / 2, size / 2, size / 2);
  grad.addColorStop(0, "rgba(28, 30, 36, 0.28)");
  grad.addColorStop(0.45, "rgba(28, 30, 36, 0.12)");
  grad.addColorStop(1, "rgba(28, 30, 36, 0.0)");
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, size, size);
  const texture = new THREE.CanvasTexture(c);
  const mesh = new THREE.Mesh(
    new THREE.PlaneGeometry(0.85, 0.85),
    new THREE.MeshBasicMaterial({
      map: texture,
      transparent: true,
      depthWrite: false,
      opacity: 0.75,
    }),
  );
  mesh.position.z = 0.001;
  mesh.renderOrder = -1;
  return mesh;
}

export class Q1Stage {
  constructor(canvas) {
    this.canvas = canvas;
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(34, 1, 0.02, 60);
    this.camera.up.set(0, 0, 1);
    this.renderer = new THREE.WebGLRenderer({
      canvas,
      antialias: true,
      alpha: true,
      powerPreference: "high-performance",
    });
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.NeutralToneMapping;
    this.renderer.toneMappingExposure = 1.02;
    this.renderer.setClearColor(0xffffff, 0);
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.VSMShadowMap;

    this.scene.environment = createStudioEnvironment(this.renderer);
    this.scene.environmentIntensity = 0.72;

    this.layers = {};
    this.bodyIndex = new Map();
    this.loaded = false;
    this.target = new THREE.Vector3(0, 0, 0.43);
    this.cameraState = { yaw: 0.88, pitch: 0.22, zoom: 1 };
    this.presentationMode = null;
    this.needsSnap = true;
    this.solidMaterial = createSolidMaterial();
    this.depthMaterial = createDepthPrePassMaterial();

    this._v0 = new THREE.Vector3();
    this._v1 = new THREE.Vector3();
    this._q0 = new THREE.Quaternion();
    this._q1 = new THREE.Quaternion();

    this.#buildEnvironment();
    this.resize();
  }

  #buildEnvironment() {
    const hemi = new THREE.HemisphereLight(0xffffff, 0xc9d0da, 0.9);
    this.scene.add(hemi);

    this.keyLight = new THREE.DirectionalLight(0xffffff, 2.2);
    this.keyLight.castShadow = true;
    this.keyLight.shadow.mapSize.set(1024, 1024);
    this.keyLight.shadow.radius = 8;
    this.keyLight.shadow.blurSamples = 14;
    this.keyLight.shadow.camera.left = -1.8;
    this.keyLight.shadow.camera.right = 1.8;
    this.keyLight.shadow.camera.top = 1.8;
    this.keyLight.shadow.camera.bottom = -1.8;
    this.keyLight.shadow.camera.near = 0.5;
    this.keyLight.shadow.camera.far = 12;
    this.keyLight.shadow.bias = -0.0003;
    this.keyLight.shadow.normalBias = 0.01;
    this.scene.add(this.keyLight);
    this.scene.add(this.keyLight.target);

    this.fillLight = new THREE.DirectionalLight(0xf6f8fc, 0.65);
    this.scene.add(this.fillLight);
    this.scene.add(this.fillLight.target);

    this.rimLight = new THREE.DirectionalLight(0xb8d4ff, 1.05);
    this.scene.add(this.rimLight);
    this.scene.add(this.rimLight.target);

    this.floor = new THREE.Mesh(
      new THREE.PlaneGeometry(36, 36),
      new THREE.ShadowMaterial({ color: 0x3b4048, opacity: 0.14 }),
    );
    this.floor.receiveShadow = true;
    this.floor.position.z = 0;
    this.scene.add(this.floor);

    const { mesh: gridMesh, uniforms: gridUniforms } = createRadialGridMesh();
    this.gridMesh = gridMesh;
    this.gridUniforms = gridUniforms;
    this.scene.add(this.gridMesh);

    this.contactShadow = createContactShadowMesh();
    this.scene.add(this.contactShadow);

    this.#updateRigAnchors(0, 0);
  }

  #updateRigAnchors(x, y) {
    this.floor.position.x = x;
    this.floor.position.y = y;
    this.gridMesh.position.x = x;
    this.gridMesh.position.y = y;
    this.gridUniforms.uCenter.value.set(x, y);

    this.keyLight.position.set(x - 1.8, y - 2.6, 5.4);
    this.keyLight.target.position.set(x, y, 0.35);
    this.keyLight.target.updateMatrixWorld();

    this.fillLight.position.set(x + 3.0, y - 1.4, 2.2);
    this.fillLight.target.position.set(x, y, 0.4);
    this.fillLight.target.updateMatrixWorld();

    this.rimLight.position.set(x + 1.4, y + 3.4, 2.6);
    this.rimLight.target.position.set(x, y, 0.45);
    this.rimLight.target.updateMatrixWorld();
  }

  async loadModel(onProgress = () => {}) {
    const loader = new STLLoader();
    const geometries = new Map();
    let completed = 0;
    await Promise.all(MESH_BODIES.map(async (name) => {
      const geometry = await loader.loadAsync(`../assets/q1_v3/meshes/${name}.STL`);
      geometry.computeVertexNormals();
      geometries.set(name, geometry);
      completed += 1;
      onProgress(completed / MESH_BODIES.length, name, completed, MESH_BODIES.length);
    }));

    this.layers.goal = this.#createGhostLayer("goal", geometries, GHOST_STYLE.goal);
    this.layers.world = this.#createGhostLayer("world", geometries, GHOST_STYLE.world);
    this.layers.sim = this.#createSolidLayer("sim", geometries);
    this.loaded = true;
  }

  #createSolidLayer(layerName, geometries) {
    const group = new THREE.Group();
    group.name = layerName;
    const meshes = new Map();
    for (const name of MESH_BODIES) {
      const mesh = new THREE.Mesh(geometries.get(name), this.solidMaterial);
      mesh.name = name;
      mesh.renderOrder = 0;
      mesh.castShadow = true;
      mesh.receiveShadow = true;
      group.add(mesh);
      meshes.set(name, mesh);
    }
    this.scene.add(group);
    return { group, depthGroup: null, meshes, depthMeshes: null, ghostMaterial: null };
  }

  #createGhostLayer(layerName, geometries, style) {
    const depthGroup = new THREE.Group();
    depthGroup.name = `${layerName}_depth`;
    const group = new THREE.Group();
    group.name = layerName;
    const ghostMaterial = createGhostMaterial(style);
    const meshes = new Map();
    const depthMeshes = new Map();

    for (const name of MESH_BODIES) {
      const geom = geometries.get(name);
      const depthMesh = new THREE.Mesh(geom, this.depthMaterial);
      depthMesh.name = `${name}_depth`;
      depthMesh.renderOrder = style.depthOrder;
      depthGroup.add(depthMesh);
      depthMeshes.set(name, depthMesh);

      const mesh = new THREE.Mesh(geom, ghostMaterial);
      mesh.name = name;
      mesh.renderOrder = style.colorOrder;
      mesh.castShadow = false;
      mesh.receiveShadow = false;
      group.add(mesh);
      meshes.set(name, mesh);
    }
    this.scene.add(depthGroup);
    this.scene.add(group);
    return { group, depthGroup, meshes, depthMeshes, ghostMaterial };
  }

  resize() {
    const width = window.innerWidth;
    const height = window.innerHeight;
    this.camera.aspect = width / Math.max(1, height);
    this.camera.updateProjectionMatrix();
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setSize(width, height, false);
    this.#updateCamera();
  }

  setCamera(yaw, pitch, zoom) {
    this.cameraState = { yaw, pitch, zoom };
    this.#updateCamera();
  }

  snapCamera() {
    this.needsSnap = true;
  }

  #updateCamera() {
    const { yaw, pitch, zoom } = this.cameraState;
    const radius = 2.25 / zoom;
    const horizontal = radius * Math.cos(pitch);
    this.camera.position.set(
      this.target.x + Math.sin(yaw) * horizontal,
      this.target.y - Math.cos(yaw) * horizontal,
      this.target.z + Math.sin(pitch) * radius,
    );
    this.camera.lookAt(this.target);
  }

  setMotion(motion) {
    this.bodyIndex = new Map(motion.bodies.map((name, index) => [name, index]));
    this.needsSnap = true;
  }

  #updatePresentation(visible) {
    const worldLayer = this.layers.world;
    if (!worldLayer) return;
    const solidWorld = !visible.sim;
    const mode = solidWorld ? "solo" : "comparison";
    if (this.presentationMode === mode) return;
    this.presentationMode = mode;

    for (const mesh of worldLayer.meshes.values()) {
      if (solidWorld) {
        mesh.material = this.solidMaterial;
        mesh.renderOrder = 0;
        mesh.castShadow = true;
        mesh.receiveShadow = true;
      } else {
        mesh.material = worldLayer.ghostMaterial;
        mesh.renderOrder = GHOST_STYLE.world.colorOrder;
        mesh.castShadow = false;
        mesh.receiveShadow = false;
      }
    }
  }

  #sampleRoot(frames, i0, i1, alpha) {
    const a = frames?.[i0]?.[0];
    if (!a || a.length < 3) return null;
    const b = frames?.[i1]?.[0];
    if (!b || b.length < 3 || i0 === i1) {
      return [a[0], a[1], a[2]];
    }
    return [
      a[0] + (b[0] - a[0]) * alpha,
      a[1] + (b[1] - a[1]) * alpha,
      a[2] + (b[2] - a[2]) * alpha,
    ];
  }

  #applyLayer(layerName, frames, i0, i1, alpha, visible, useDepthPrePass) {
    const layer = this.layers[layerName];
    if (!layer) return;
    const f0 = frames?.[i0];
    const f1 = frames?.[i1] || f0;
    const show = Boolean(visible && f0);
    layer.group.visible = show;
    if (layer.depthGroup) {
      layer.depthGroup.visible = Boolean(show && useDepthPrePass);
    }
    if (!show) return;

    for (const [name, mesh] of layer.meshes) {
      const index = this.bodyIndex.get(name);
      const t0 = f0?.[index];
      const depthMesh = layer.depthMeshes?.get(name);
      if (!t0 || t0.length < 7) {
        mesh.visible = false;
        if (depthMesh) depthMesh.visible = false;
        continue;
      }
      mesh.visible = true;
      if (depthMesh) depthMesh.visible = true;

      const t1 = f1?.[index];
      if (!t1 || t1.length < 7 || i0 === i1 || alpha <= 0) {
        mesh.position.set(t0[0], t0[1], t0[2]);
        mesh.quaternion.set(t0[3], t0[4], t0[5], t0[6]);
      } else {
        this._v0.set(t0[0], t0[1], t0[2]);
        this._v1.set(t1[0], t1[1], t1[2]);
        mesh.position.copy(this._v0).lerp(this._v1, alpha);

        this._q0.set(t0[3], t0[4], t0[5], t0[6]);
        this._q1.set(t1[3], t1[4], t1[5], t1[6]);
        mesh.quaternion.copy(this._q0).slerp(this._q1, alpha);
      }

      if (depthMesh) {
        depthMesh.position.copy(mesh.position);
        depthMesh.quaternion.copy(mesh.quaternion);
      }
    }
  }

  render(motion, frameFloat, visible, dt = 0.016) {
    if (!this.loaded || !motion) {
      this.renderer.render(this.scene, this.camera);
      return;
    }

    const maxIdx = Math.max(0, motion.frame_count - 1);
    const clamped = THREE.MathUtils.clamp(frameFloat, 0, maxIdx);
    const i0 = Math.floor(clamped);
    const i1 = Math.min(maxIdx, i0 + 1);
    const alpha = clamped - i0;

    const activeFrames =
      (visible.sim && motion.frames.sim) ||
      (visible.world && motion.frames.world) ||
      (visible.goal && motion.frames.goal) ||
      motion.frames.sim ||
      motion.frames.world ||
      motion.frames.goal;
    const root = this.#sampleRoot(activeFrames, i0, i1, alpha) || [0, 0, 0.43];

    const goalZ = Math.max(0.32, Math.min(0.62, root[2]));
    if (this.needsSnap) {
      this.target.set(root[0], root[1], goalZ);
      this.needsSnap = false;
    } else {
      const followRate = 1 - Math.exp(-Math.min(0.1, dt) / 0.14);
      this.target.x += (root[0] - this.target.x) * followRate;
      this.target.y += (root[1] - this.target.y) * followRate;
      this.target.z += (goalZ - this.target.z) * (followRate * 0.45);
    }

    this.#updateRigAnchors(this.target.x, this.target.y);
    this.#updateCamera();

    const showShadow = Boolean(visible.sim || visible.world || visible.goal);
    this.contactShadow.visible = showShadow;
    if (showShadow) {
      const heightFactor = THREE.MathUtils.clamp((root[2] - 0.35) / 0.7, 0, 1);
      const scale = 0.92 + heightFactor * 0.55;
      this.contactShadow.position.x = root[0];
      this.contactShadow.position.y = root[1];
      this.contactShadow.scale.set(scale, scale, 1);
      this.contactShadow.material.opacity = 0.75 * (1 - heightFactor * 0.55);
    }

    this.#updatePresentation(visible);
    const worldUsesDepthPrePass = visible.sim;
    this.#applyLayer("goal", motion.frames.goal, i0, i1, alpha, visible.goal, true);
    this.#applyLayer("world", motion.frames.world, i0, i1, alpha, visible.world, worldUsesDepthPrePass);
    this.#applyLayer("sim", motion.frames.sim, i0, i1, alpha, visible.sim, false);

    this.renderer.render(this.scene, this.camera);
  }
}
