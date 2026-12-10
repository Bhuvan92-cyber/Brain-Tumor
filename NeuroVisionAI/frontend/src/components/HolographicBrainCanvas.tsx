import { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';

interface HolographicBrainCanvasProps {
  showBrainShell: boolean;
  showTumor: boolean;
  showLabels: boolean;
  visiblePartIds: string[];
  tumorXPct: number | null;
  tumorYPct: number | null;
  tumorAreaPct: number | null;
  uncertaintyHaloScale: number;
  uncertaintyScore: number | null;
  peelLevel: number; // 0 (full cortex) -> 100 (outer cortex & structures peeled away)
  clipEnabled: boolean;
  clipAxis: 'x' | 'y' | 'z';
  clipOffset: number; // -1.2 to 1.2
  previewUrl: string | null;
  zoom: number;
  isFullscreen?: boolean;
}

interface LabelProjection {
  id: string;
  name: string;
  dotX: number;
  dotY: number;
  labelX: number;
  labelY: number;
  color: string;
  alignRight: boolean;
}

const LABEL_META: Record<string, { name: string; color: string; offset: [number, number] }> = {
  hippocampus: { name: 'Hippocampus & Thalamus', color: '#b45309', offset: [115, -18] },
  ventricle: { name: 'Hypothalamus', color: '#b45309', offset: [-120, 8] },
  corpus_callosum: { name: 'Corpus Callosum', color: '#334155', offset: [110, -56] },
  temporal_gyrus: { name: 'Pituitary Gland', color: '#b45309', offset: [-115, 44] },
  brainstem: { name: 'Pons & Brainstem', color: '#334155', offset: [100, 48] },
};

function createDetailedHemisphere(side: -1 | 1): THREE.BufferGeometry {
  const geo = new THREE.SphereGeometry(0.84, 96, 72);
  const pos = geo.attributes.position;
  const colors = new Float32Array(pos.count * 3);

  for (let i = 0; i < pos.count; i++) {
    let x = pos.getX(i);
    let y = pos.getY(i);
    let z = pos.getZ(i);

    if (side === -1 && x > 0) x *= 0.04;
    if (side === 1 && x < 0) x *= 0.04;

    z *= 1.34;
    y *= 0.90;

    if (z > 0.2) {
      x *= 1.0 - (z - 0.2) * 0.20;
    }

    if (y < 0.05 && z > -0.35 && z < 0.55 && Math.abs(x) > 0.25) {
      const tempW =
        Math.exp(-Math.pow((z - 0.1) / 0.36, 2)) *
        Math.exp(-Math.pow((y + 0.24) / 0.26, 2));
      x += side * 0.14 * tempW;
      y -= 0.12 * tempW;
    }

    if (y < -0.35) {
      y = -0.35 + (y + 0.35) * 0.32;
    }

    const warpX = x + Math.sin(z * 4.5 + y * 3.5) * 0.14;
    const warpZ = z + Math.cos(x * 4.5 - y * 4.0) * 0.14;
    const gyri =
      Math.sin(warpX * 13.0 + warpZ * 9.0) * Math.cos(y * 12.0 - warpZ * 7.5) * 0.042 +
      Math.sin(warpZ * 19.0 + y * 13.0) * 0.016;

    const len = Math.sqrt(x * x + y * y + z * z) || 1;
    x += (x / len) * gyri + side * 0.04;
    y += (y / len) * gyri;
    z += (z / len) * gyri;
    pos.setXYZ(i, x, y, z);

    const shade = Math.min(1.0, Math.max(0.28, 0.72 + gyri * 7.5));
    colors[i * 3] = 0.44 * shade;
    colors[i * 3 + 1] = 0.54 * shade;
    colors[i * 3 + 2] = 0.68 * shade;
  }

  geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  geo.computeVertexNormals();
  return geo;
}

function createCerebellum(side: -1 | 1): THREE.BufferGeometry {
  const geo = new THREE.SphereGeometry(0.32, 56, 40);
  const pos = geo.attributes.position;
  const colors = new Float32Array(pos.count * 3);

  for (let i = 0; i < pos.count; i++) {
    let x = pos.getX(i) * 1.12;
    let y = pos.getY(i) * 0.72;
    let z = pos.getZ(i) * 0.88;
    const folia = Math.sin(y * 48.0) * 0.018;
    y += folia;
    x += side * 0.22;
    y -= 0.48;
    z -= 0.52;
    pos.setXYZ(i, x, y, z);

    const shade = Math.min(1.0, Math.max(0.28, 0.66 + folia * 11.0));
    colors[i * 3] = 0.40 * shade;
    colors[i * 3 + 1] = 0.50 * shade;
    colors[i * 3 + 2] = 0.64 * shade;
  }
  geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  geo.computeVertexNormals();
  return geo;
}

function createCorpusCallosumMesh(mat: THREE.Material): THREE.Mesh {
  const curve = new THREE.CatmullRomCurve3([
    new THREE.Vector3(0, 0.06, 0.36),
    new THREE.Vector3(0, 0.20, 0.44),
    new THREE.Vector3(0, 0.34, 0.20),
    new THREE.Vector3(0, 0.34, -0.10),
    new THREE.Vector3(0, 0.22, -0.36),
  ]);
  const geo = new THREE.TubeGeometry(curve, 36, 0.075, 16, false);
  geo.scale(1.35, 0.85, 1.0);
  return new THREE.Mesh(geo, mat);
}

function createHippocampusAndThalamusGroup(mat: THREE.Material): THREE.Group {
  const group = new THREE.Group();
  ([-1, 1] as const).forEach((side) => {
    const hipCurve = new THREE.CatmullRomCurve3([
      new THREE.Vector3(side * 0.32, -0.22, 0.20),
      new THREE.Vector3(side * 0.36, -0.14, 0.02),
      new THREE.Vector3(side * 0.28, -0.02, -0.16),
      new THREE.Vector3(side * 0.16, 0.12, -0.12),
    ]);
    group.add(new THREE.Mesh(new THREE.TubeGeometry(hipCurve, 28, 0.048, 12, false), mat));

    const thal = new THREE.Mesh(new THREE.SphereGeometry(0.12, 24, 18), mat);
    thal.position.set(side * 0.14, 0.04, -0.02);
    thal.scale.set(0.85, 0.80, 1.35);
    group.add(thal);
  });
  return group;
}

function createHypothalamusGroup(mat: THREE.Material): THREE.Group {
  const group = new THREE.Group();
  const points = [
    new THREE.Vector2(0.02, -0.14),
    new THREE.Vector2(0.11, -0.04),
    new THREE.Vector2(0.14, 0.05),
    new THREE.Vector2(0.06, 0.11),
    new THREE.Vector2(0.0, 0.12),
  ];
  const geo = new THREE.LatheGeometry(points, 24);
  const mesh = new THREE.Mesh(geo, mat);
  mesh.position.set(0, -0.18, 0.15);
  group.add(mesh);
  return group;
}

function createPituitaryGroup(mat: THREE.Material): THREE.Group {
  const group = new THREE.Group();
  const stalk = new THREE.Mesh(new THREE.CylinderGeometry(0.022, 0.018, 0.14, 12), mat);
  stalk.position.set(0, -0.35, 0.18);
  stalk.rotation.x = 0.22;
  group.add(stalk);

  const antLobe = new THREE.Mesh(new THREE.SphereGeometry(0.058, 20, 16), mat);
  antLobe.position.set(0, -0.44, 0.21);
  antLobe.scale.set(1.2, 0.85, 1.0);
  group.add(antLobe);
  return group;
}

function createBrainstemMesh(mat: THREE.Material): THREE.Mesh {
  const profile = [
    new THREE.Vector2(0.06, -0.46),
    new THREE.Vector2(0.085, -0.26),
    new THREE.Vector2(0.165, -0.06),
    new THREE.Vector2(0.12, 0.14),
    new THREE.Vector2(0.08, 0.22),
  ];
  const geo = new THREE.LatheGeometry(profile, 28);
  const mesh = new THREE.Mesh(geo, mat);
  mesh.position.set(0, -0.58, -0.10);
  mesh.rotation.x = 0.24;
  return mesh;
}

function createLobulatedTumorGroup(): { group: THREE.Group; haloMesh: THREE.Mesh } {
  const group = new THREE.Group();
  const tumorMat = new THREE.MeshPhysicalMaterial({
    color: 0xe11d48,
    emissive: 0xbe123c,
    emissiveIntensity: 0.45,
    roughness: 0.35,
    clearcoat: 0.55,
  });

  const offsets: [number, number, number, number][] = [
    [0, 0, 0, 0.12],
    [0.08, 0.05, 0.04, 0.08],
    [-0.08, 0.04, -0.04, 0.08],
    [0.04, -0.07, 0.05, 0.075],
    [-0.04, -0.05, 0.07, 0.07],
    [0.02, 0.08, -0.05, 0.07],
  ];
  offsets.forEach(([ox, oy, oz, r]) => {
    const m = new THREE.Mesh(new THREE.SphereGeometry(r, 20, 16), tumorMat);
    m.position.set(ox, oy, oz);
    m.renderOrder = 1; // 1 = Tumor Core
    group.add(m);
  });

  // Translucent Spatial Uncertainty / Edema Halo
  const haloMat = new THREE.MeshBasicMaterial({
    color: 0xf59e0b,
    transparent: true,
    opacity: 0.20,
    depthWrite: false,
  });
  const haloMesh = new THREE.Mesh(new THREE.SphereGeometry(0.18, 24, 18), haloMat);
  haloMesh.renderOrder = 2; // 2 = Uncertainty / Edema Halo
  group.add(haloMesh);
  return { group, haloMesh };
}

export function HolographicBrainCanvas({
  showBrainShell,
  showTumor,
  showLabels,
  visiblePartIds,
  tumorXPct,
  tumorYPct,
  tumorAreaPct,
  uncertaintyHaloScale,
  uncertaintyScore,
  peelLevel,
  clipEnabled,
  clipAxis,
  clipOffset,
  previewUrl,
  zoom,
  isFullscreen = false,
}: HolographicBrainCanvasProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const brainShellGroupRef = useRef<THREE.Group | null>(null);
  const cortexMatRef = useRef<THREE.MeshPhysicalMaterial | null>(null);
  const amberMatRef = useRef<THREE.MeshPhysicalMaterial | null>(null);
  const slateMatRef = useRef<THREE.MeshPhysicalMaterial | null>(null);
  const tumorGroupRef = useRef<THREE.Group | null>(null);
  const haloMeshRef = useRef<THREE.Mesh | null>(null);
  const slicePlaneRef = useRef<THREE.Mesh | null>(null);
  const clipPlaneRef = useRef<THREE.Plane>(new THREE.Plane(new THREE.Vector3(-1, 0, 0), 1.5));
  const structureObjsRef = useRef<Record<string, THREE.Object3D>>({});
  const cameraRef = useRef<THREE.PerspectiveCamera | null>(null);
  const rendererRef = useRef<THREE.WebGLRenderer | null>(null);
  const recomputeLabelsRef = useRef<() => void>(() => {});
  const [labels, setLabels] = useState<LabelProjection[]>([]);

  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    const width = container.clientWidth || 560;
    const height = container.clientHeight || 320;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0xf8fafc);

    const camera = new THREE.PerspectiveCamera(38, width / height, 0.1, 100);
    camera.position.set(0, 0.10, 3.8);
    cameraRef.current = camera;

    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.localClippingEnabled = true;
    renderer.setSize(width, height);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    rendererRef.current = renderer;
    container.innerHTML = '';
    container.appendChild(renderer.domElement);

    scene.add(new THREE.AmbientLight(0xffffff, 0.9));
    const keyLight = new THREE.DirectionalLight(0xffffff, 1.2);
    keyLight.position.set(3, 4, 4);
    scene.add(keyLight);
    const rimLight = new THREE.DirectionalLight(0x93c5fd, 0.7);
    rimLight.position.set(-3, -2, -3);
    scene.add(rimLight);

    const rootGroup = new THREE.Group();
    rootGroup.rotation.set(0.32, -0.22, 0);
    scene.add(rootGroup);

    const clipPlane = clipPlaneRef.current;

    const shellGroup = new THREE.Group();
    const cortexMat = new THREE.MeshPhysicalMaterial({
      vertexColors: true,
      transparent: true,
      opacity: 0.28,
      roughness: 0.35,
      metalness: 0.04,
      clearcoat: 0.45,
      depthWrite: false,
      side: THREE.DoubleSide,
      clippingPlanes: [clipPlane],
    });
    cortexMatRef.current = cortexMat;

    ([-1, 1] as const).forEach((side) => {
      const hemi = new THREE.Mesh(createDetailedHemisphere(side), cortexMat);
      hemi.renderOrder = 4;
      const cereb = new THREE.Mesh(createCerebellum(side), cortexMat);
      cereb.renderOrder = 4;
      shellGroup.add(hemi);
      shellGroup.add(cereb);
    });
    rootGroup.add(shellGroup);
    brainShellGroupRef.current = shellGroup;

    const { group: tumorGroup, haloMesh } = createLobulatedTumorGroup();
    rootGroup.add(tumorGroup);
    tumorGroupRef.current = tumorGroup;
    haloMeshRef.current = haloMesh;

    const sliceGeo = new THREE.PlaneGeometry(1.48, 1.85);
    sliceGeo.rotateX(-Math.PI / 2);
    const sliceMat = new THREE.MeshBasicMaterial({
      transparent: true,
      opacity: 0.48,
      side: THREE.DoubleSide,
      depthWrite: false,
    });
    const sliceMesh = new THREE.Mesh(sliceGeo, sliceMat);
    sliceMesh.position.set(0, 0.04, 0);
    sliceMesh.visible = false;
    rootGroup.add(sliceMesh);
    slicePlaneRef.current = sliceMesh;

    const amberMat = new THREE.MeshPhysicalMaterial({
      color: 0xf59e0b,
      emissive: 0xd97706,
      emissiveIntensity: 0.22,
      transparent: true,
      opacity: 0.65,
      roughness: 0.35,
      clippingPlanes: [clipPlane],
    });
    amberMatRef.current = amberMat;

    const slateMat = new THREE.MeshPhysicalMaterial({
      color: 0x64748b,
      emissive: 0x334155,
      emissiveIntensity: 0.15,
      transparent: true,
      opacity: 0.68,
      roughness: 0.35,
      clippingPlanes: [clipPlane],
    });
    slateMatRef.current = slateMat;

    const structObjs: Record<string, THREE.Object3D> = {
      corpus_callosum: createCorpusCallosumMesh(slateMat),
      hippocampus: createHippocampusAndThalamusGroup(amberMat),
      ventricle: createHypothalamusGroup(amberMat),
      temporal_gyrus: createPituitaryGroup(amberMat),
      brainstem: createBrainstemMesh(slateMat),
    };
    Object.values(structObjs).forEach((obj) => {
      obj.traverse((child) => {
        if (child instanceof THREE.Mesh) {
          child.renderOrder = 3;
        }
      });
      rootGroup.add(obj);
    });
    structureObjsRef.current = structObjs;

    const tmpVec = new THREE.Vector3();
    const box = new THREE.Box3();
    const projectObj = (obj: THREE.Object3D, w: number, h: number) => {
      box.setFromObject(obj);
      box.getCenter(tmpVec);
      tmpVec.project(camera);
      return {
        x: (tmpVec.x * 0.5 + 0.5) * w,
        y: (-tmpVec.y * 0.5 + 0.5) * h,
      };
    };

    const renderAndProject = () => {
      renderer.render(scene, camera);
      const w = container.clientWidth || 560;
      const h = container.clientHeight || 320;
      const nextLabels: LabelProjection[] = [];

      if (tumorGroup.visible) {
        const p = projectObj(tumorGroup, w, h);
        const goLeft = p.x > w * 0.45;
        nextLabels.push({
          id: 'tumor',
          name: 'Tumor (Mass)',
          dotX: p.x,
          dotY: p.y,
          labelX: goLeft ? Math.max(105, p.x - 55) : Math.min(w - 105, p.x + 55),
          labelY: Math.max(44, p.y - 42),
          color: '#e11d48',
          alignRight: goLeft,
        });
      }

      Object.entries(structObjs).forEach(([id, obj]) => {
        if (!obj.visible) return;
        const meta = LABEL_META[id];
        const p = projectObj(obj, w, h);
        const goLeft = meta.offset[0] < 0;
        const lx = goLeft
          ? Math.max(115, p.x + meta.offset[0] * 0.65)
          : Math.min(w - 125, p.x + meta.offset[0] * 0.65);
        const ly = Math.min(h - 72, Math.max(44, p.y + meta.offset[1] * 0.75));
        nextLabels.push({
          id,
          name: meta.name,
          dotX: p.x,
          dotY: p.y,
          labelX: lx,
          labelY: ly,
          color: meta.color,
          alignRight: goLeft,
        });
      });
      setLabels(nextLabels);
    };
    recomputeLabelsRef.current = renderAndProject;

    let dragging = false;
    let lastX = 0;
    let lastY = 0;
    const dom = renderer.domElement;

    const onDown = (e: PointerEvent) => {
      dragging = true;
      lastX = e.clientX;
      lastY = e.clientY;
      dom.setPointerCapture(e.pointerId);
    };
    const onMove = (e: PointerEvent) => {
      if (!dragging) return;
      const dx = e.clientX - lastX;
      const dy = e.clientY - lastY;
      lastX = e.clientX;
      lastY = e.clientY;
      rootGroup.rotation.y += dx * 0.01;
      rootGroup.rotation.x = Math.max(-1.2, Math.min(1.2, rootGroup.rotation.x + dy * 0.008));
      renderAndProject();
    };
    const onUp = () => {
      dragging = false;
    };

    dom.addEventListener('pointerdown', onDown);
    dom.addEventListener('pointermove', onMove);
    dom.addEventListener('pointerup', onUp);

    const resizeObserver = new ResizeObserver(() => {
      const w = container.clientWidth || 560;
      const h = container.clientHeight || 320;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
      renderAndProject();
    });
    resizeObserver.observe(container);

    renderAndProject();

    return () => {
      resizeObserver.disconnect();
      dom.removeEventListener('pointerdown', onDown);
      dom.removeEventListener('pointermove', onMove);
      dom.removeEventListener('pointerup', onUp);
      renderer.dispose();
    };
  }, []);

  useEffect(() => {
    // Layer Peeling: 0-60% peels outer cortex; 60-100% peels internal structures
    const cortexOpacity = Math.max(0.0, 0.30 * (1.0 - Math.min(1.0, peelLevel / 60)));
    const structOpacity =
      peelLevel <= 50 ? 0.65 : Math.max(0.08, 0.65 * (1.0 - (peelLevel - 50) / 55));

    if (cortexMatRef.current) {
      cortexMatRef.current.opacity = cortexOpacity;
    }
    if (amberMatRef.current) {
      amberMatRef.current.opacity = structOpacity;
    }
    if (slateMatRef.current) {
      slateMatRef.current.opacity = structOpacity;
    }
    if (brainShellGroupRef.current) {
      brainShellGroupRef.current.visible = showBrainShell && cortexOpacity > 0.01;
    }

    // Clipping plane update
    const cp = clipPlaneRef.current;
    if (!clipEnabled) {
      cp.normal.set(0, 0, 1);
      cp.constant = 5.0; // Effectively disabled
    } else {
      if (clipAxis === 'x') cp.normal.set(-1, 0, 0);
      else if (clipAxis === 'y') cp.normal.set(0, -1, 0);
      else cp.normal.set(0, 0, -1);
      cp.constant = clipOffset;
    }

    if (tumorGroupRef.current) {
      tumorGroupRef.current.visible = showTumor;
      const areaScale =
        tumorAreaPct && tumorAreaPct > 0
          ? Math.min(2.1, Math.max(0.65, Math.sqrt(tumorAreaPct / 3.5)))
          : 1.0;
      tumorGroupRef.current.scale.setScalar(areaScale);
      if (tumorXPct != null && tumorYPct != null) {
        const x3d = ((tumorXPct - 50) / 50) * 0.58;
        const z3d = ((50 - tumorYPct) / 50) * 0.72;
        tumorGroupRef.current.position.set(x3d, 0.08, z3d);
      } else {
        tumorGroupRef.current.position.set(0.0, 0.06, 0.06);
      }
    }

    // Uncertainty Halo scale & opacity modulated by uncertaintyScore
    if (haloMeshRef.current) {
      haloMeshRef.current.scale.setScalar(uncertaintyHaloScale);
      const hMat = haloMeshRef.current.material as THREE.MeshBasicMaterial;
      hMat.opacity = Math.min(0.36, 0.14 + (uncertaintyScore ?? 0.3) * 0.22);
    }

    if (slicePlaneRef.current) {
      if (previewUrl && showBrainShell) {
        const mat = slicePlaneRef.current.material as THREE.MeshBasicMaterial;
        const loader = new THREE.TextureLoader();
        loader.setCrossOrigin('anonymous');
        loader.load(previewUrl, (tex) => {
          mat.map = tex;
          mat.needsUpdate = true;
          if (slicePlaneRef.current) slicePlaneRef.current.visible = true;
          recomputeLabelsRef.current();
        });
      } else {
        slicePlaneRef.current.visible = false;
      }
    }

    Object.entries(structureObjsRef.current).forEach(([id, obj]) => {
      obj.visible = visiblePartIds.includes(id);
    });
    if (cameraRef.current) {
      cameraRef.current.position.z = 3.8 / zoom;
    }
    recomputeLabelsRef.current();
  }, [
    showBrainShell,
    showTumor,
    visiblePartIds,
    tumorXPct,
    tumorYPct,
    tumorAreaPct,
    uncertaintyHaloScale,
    uncertaintyScore,
    peelLevel,
    clipEnabled,
    clipAxis,
    clipOffset,
    previewUrl,
    zoom,
    isFullscreen,
  ]);

  return (
    <div
      className={`relative w-full overflow-hidden rounded-xl border border-slate-200 bg-slate-50 ${
        isFullscreen ? 'h-[78vh]' : 'h-80'
      }`}
    >
      <div ref={containerRef} className="size-full cursor-grab active:cursor-grabbing" />

      {showLabels && (
        <svg className="pointer-events-none absolute inset-0 size-full">
          {labels.map((lbl) => (
            <g key={lbl.id}>
              <line
                x1={lbl.dotX}
                y1={lbl.dotY}
                x2={lbl.labelX}
                y2={lbl.labelY}
                stroke={lbl.color}
                strokeWidth="1.2"
                strokeOpacity="0.7"
              />
              <circle cx={lbl.dotX} cy={lbl.dotY} r="3" fill={lbl.color} stroke="#ffffff" strokeWidth="1" />
            </g>
          ))}
        </svg>
      )}

      {showLabels && (
        <div className="pointer-events-none absolute inset-0 overflow-hidden">
          {labels.map((lbl) => (
            <span
              key={lbl.id}
              style={{ left: `${lbl.labelX}px`, top: `${lbl.labelY}px`, color: lbl.color }}
              className={`absolute -translate-y-1/2 rounded bg-white/90 px-1.5 py-0.5 text-[10px] font-semibold whitespace-nowrap shadow-xs ${
                lbl.alignRight ? '-translate-x-full' : ''
              }`}
            >
              {lbl.name}
            </span>
          ))}
        </div>
      )}

      <div className="pointer-events-none absolute bottom-2.5 left-2.5 rounded-lg border border-slate-200 bg-white/90 px-2.5 py-1.5 text-[10px] text-slate-700 shadow-xs">
        <div className="flex items-center gap-1.5">
          <span className="size-2.5 rounded-xs bg-rose-600" />
          <span>Tumor Core</span>
        </div>
        <div className="mt-0.5 flex items-center gap-1.5">
          <span className="size-2.5 rounded-xs bg-amber-500" />
          <span>Uncertainty Halo / Nearby</span>
        </div>
        <div className="mt-0.5 flex items-center gap-1.5">
          <span className="size-2.5 rounded-xs bg-slate-500" />
          <span>Unaffected Tissue</span>
        </div>
      </div>
    </div>
  );
}
