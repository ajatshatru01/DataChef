import { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { useAppStore } from "../../store/useAppStore";

interface MagnifierIcon3DProps {
  size?: number;
  hovered?: boolean;
  className?: string;
}

/**
 * Generates a compact studio PMREM environment texture with:
 *  - a wide cool softbox strip (upper-left key reflection)
 *  - a narrower warm amber return strip (lower-right brass bounce)
 *  - subtle neutral side fills and dark floor bounce for crisp metallic separation.
 */
function buildStudioEnvironment(renderer: THREE.WebGLRenderer, isDark: boolean) {
  const pmrem = new THREE.PMREMGenerator(renderer);
  pmrem.compileEquirectangularShader();

  const envScene = new THREE.Scene();
  envScene.background = new THREE.Color(isDark ? 0x16191f : 0x20252d);

  const addPanel = (
    w: number,
    h: number,
    color: number,
    intensity: number,
    pos: [number, number, number],
    lookAt: [number, number, number] = [0, 0, 0]
  ) => {
    const geo = new THREE.PlaneGeometry(w, h);
    const mat = new THREE.MeshBasicMaterial({
      color: new THREE.Color(color).multiplyScalar(intensity),
      side: THREE.DoubleSide,
    });
    const mesh = new THREE.Mesh(geo, mat);
    mesh.position.set(...pos);
    mesh.lookAt(...lookAt);
    envScene.add(mesh);
  };

  // Wide cool overhead-left strip
  addPanel(14, 4.2, 0xeaf4ff, isDark ? 3.2 : 2.9, [-4, 6, 4.5]);
  // Narrower warm cream-amber return strip (lights the brass collar & rim shoulder)
  addPanel(3.8, 8.5, 0xffe0b2, isDark ? 2.6 : 2.4, [6.5, -2.5, 3.5]);
  // Soft top rim strip for bright bezel edge catch
  addPanel(10, 2.2, 0xffffff, isDark ? 2.5 : 2.2, [0, 8, -2]);
  // Quiet cool side card so opposite rim does not crush completely black
  addPanel(6, 6, 0x8fb4d4, 0.9, [-7, 0, -2]);
  // Slight warm bottom bounce for the handle underside
  addPanel(8, 3, 0xd8b48c, 0.7, [1, -7, 3]);

  const rt = pmrem.fromScene(envScene, 0.03);

  envScene.traverse((obj) => {
    if (obj instanceof THREE.Mesh) {
      obj.geometry.dispose();
      if (obj.material instanceof THREE.Material) obj.material.dispose();
    }
  });
  pmrem.dispose();

  return rt;
}

/**
 * Tiny procedural grain texture so the turned oiled walnut handle
 * has organic micro-variation rather than looking like smooth brown plastic.
 */
function createWoodTexture(): THREE.CanvasTexture {
  const c = document.createElement("canvas");
  c.width = 128;
  c.height = 128;
  const ctx = c.getContext("2d");
  if (ctx) {
    ctx.fillStyle = "#5c3926";
    ctx.fillRect(0, 0, 128, 128);
    for (let i = 0; i < 90; i++) {
      const y = (i / 90) * 128;
      const alpha = 0.08 + ((Math.sin(i * 2.7) + 1) / 2) * 0.14;
      ctx.fillStyle = i % 3 === 0 ? `rgba(28, 14, 7, ${alpha})` : `rgba(130, 86, 54, ${alpha * 0.8})`;
      ctx.fillRect(0, y, 128, 1.5);
    }
  }
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.needsUpdate = true;
  return tex;
}

/**
 * Builds the miniature precision loupe / magnifying glass assembly:
 *  - Lathed anodized steel bezel rim with radiused shoulders
 *  - Satin brass inner retaining ring
 *  - Thin bi-convex optical glass lens (clear with subtle sky-blue edge tint & specular glint)
 *  - Stepped machined brass collar ferrule
 *  - Turned oiled-walnut handle with rounded brass finial butt cap
 */
function buildMagnifierAssembly(isDark: boolean) {
  const root = new THREE.Group();
  const poseGroup = new THREE.Group();
  root.add(poseGroup);

  const woodTex = createWoodTexture();

  // Materials calibrated for clear reflectance separation: anodized metal / satin brass / oiled wood / glass
  const bezelMat = new THREE.MeshPhysicalMaterial({
    color: isDark ? 0x8ea4ba : 0x26384b,
    metalness: 0.9,
    roughness: isDark ? 0.24 : 0.26,
    clearcoat: 0.45,
    clearcoatRoughness: 0.18,
    envMapIntensity: isDark ? 1.35 : 1.25,
  });

  const brassMat = new THREE.MeshPhysicalMaterial({
    color: isDark ? 0xe0b267 : 0xba863c,
    metalness: 0.92,
    roughness: 0.24,
    clearcoat: 0.35,
    clearcoatRoughness: 0.2,
    envMapIntensity: isDark ? 1.4 : 1.3,
  });

  const handleMat = new THREE.MeshPhysicalMaterial({
    map: woodTex,
    color: isDark ? 0xb57c56 : 0x8c5636,
    metalness: 0.04,
    roughness: 0.42,
    clearcoat: 0.32,
    clearcoatRoughness: 0.32,
    envMapIntensity: 0.75,
  });

  const glassMat = new THREE.MeshPhysicalMaterial({
    color: isDark ? 0xc2e2f7 : 0xaad2ea,
    metalness: 0.05,
    roughness: 0.06,
    clearcoat: 1.0,
    clearcoatRoughness: 0.04,
    transparent: true,
    opacity: isDark ? 0.28 : 0.32,
    depthWrite: false,
    side: THREE.DoubleSide,
    envMapIntensity: 1.6,
  });

  const glintMat = new THREE.MeshBasicMaterial({
    color: isDark ? 0xf0f8ff : 0xffffff,
    transparent: true,
    opacity: isDark ? 0.55 : 0.72,
    depthWrite: false,
    side: THREE.DoubleSide,
  });

  const geometries: THREE.BufferGeometry[] = [];
  const materials: THREE.Material[] = [bezelMat, brassMat, handleMat, glassMat, glintMat];
  const register = <T extends THREE.BufferGeometry>(g: T): T => {
    geometries.push(g);
    return g;
  };

  // Sub-group centered so lens rim (top-left) and handle butt-cap (bottom-right) balance symmetrically around (0,0)
  const head = new THREE.Group();
  head.position.set(-0.22, 0.22, 0);
  poseGroup.add(head);

  const rimOrientation = new THREE.Group();
  rimOrientation.rotation.x = Math.PI / 2;
  head.add(rimOrientation);

  // 1) Machined outer bezel ring — Lathe cross-section with small corner radii for travelling highlights
  const rimProfile: THREE.Vector2[] = [
    new THREE.Vector2(0.455, -0.055),
    new THREE.Vector2(0.47, -0.095),
    new THREE.Vector2(0.51, -0.115),
    new THREE.Vector2(0.565, -0.115),
    new THREE.Vector2(0.595, -0.095),
    new THREE.Vector2(0.608, -0.055),
    new THREE.Vector2(0.614, 0.0),
    new THREE.Vector2(0.608, 0.055),
    new THREE.Vector2(0.595, 0.095),
    new THREE.Vector2(0.565, 0.115),
    new THREE.Vector2(0.51, 0.115),
    new THREE.Vector2(0.47, 0.095),
    new THREE.Vector2(0.455, 0.055),
    new THREE.Vector2(0.455, -0.055),
  ];
  const rimGeo = register(new THREE.LatheGeometry(rimProfile, 56));
  const rimMesh = new THREE.Mesh(rimGeo, bezelMat);
  rimOrientation.add(rimMesh);

  // 2) Thin satin brass inner retaining ring on the front face
  const innerRingGeo = register(new THREE.TorusGeometry(0.476, 0.024, 16, 56));
  const innerRingFront = new THREE.Mesh(innerRingGeo, brassMat);
  innerRingFront.position.z = 0.082;
  head.add(innerRingFront);

  // Subtle rear brass shoulder ring so depth reads clearly at any angle
  const innerRingBack = new THREE.Mesh(innerRingGeo, brassMat);
  innerRingBack.position.z = -0.082;
  head.add(innerRingBack);

  // 3) Thin double-convex optical lens (subtle dome profile)
  const lensPts: THREE.Vector2[] = [];
  const segs = 14;
  for (let i = 0; i <= segs; i++) {
    const t = i / segs;
    const r = t * 0.46;
    const y = Math.cos(t * (Math.PI / 2)) * 0.068;
    lensPts.push(new THREE.Vector2(r, y));
  }
  for (let i = segs; i >= 0; i--) {
    const t = i / segs;
    const r = t * 0.46;
    const y = -Math.cos(t * (Math.PI / 2)) * 0.058;
    lensPts.push(new THREE.Vector2(r, y));
  }
  const lensGeo = register(new THREE.LatheGeometry(lensPts, 48));
  const lensMesh = new THREE.Mesh(lensGeo, glassMat);
  rimOrientation.add(lensMesh);

  // 4) Crisp curved optical lens glint arc (reads clearly even down at 30px!)
  const glintGeo = register(new THREE.RingGeometry(0.285, 0.365, 24, 1, Math.PI * 0.62, Math.PI * 0.34));
  const glintMesh = new THREE.Mesh(glintGeo, glintMat);
  glintMesh.position.z = 0.072;
  head.add(glintMesh);

  const glintDotGeo = register(new THREE.CircleGeometry(0.036, 16));
  const glintDot = new THREE.Mesh(glintDotGeo, glintMat);
  glintDot.position.set(-0.145, 0.315, 0.074);
  head.add(glintDot);

  // 5) Handle + stepped brass collar ferrule radiating diagonally lower-right (+x, -y) from rim
  const handleGroup = new THREE.Group();
  handleGroup.rotation.z = -Math.PI * 0.75; // +Y points down-right (-45°)
  handleGroup.position.set(0.0, 0.0, 0.0);
  head.add(handleGroup);

  // Brass collar ferrule (bridges outer rim r=0.59 to wood grip)
  const collarProfile: THREE.Vector2[] = [
    new THREE.Vector2(0.01, 0.56),
    new THREE.Vector2(0.095, 0.565),
    new THREE.Vector2(0.118, 0.595),
    new THREE.Vector2(0.122, 0.655),
    new THREE.Vector2(0.096, 0.685),
    new THREE.Vector2(0.112, 0.72),
    new THREE.Vector2(0.118, 0.77),
    new THREE.Vector2(0.105, 0.79),
    new THREE.Vector2(0.01, 0.79),
  ];
  const collarGeo = register(new THREE.LatheGeometry(collarProfile, 36));
  const collarMesh = new THREE.Mesh(collarGeo, brassMat);
  handleGroup.add(collarMesh);

  // Turned walnut handle body (subtle ergonomic swell)
  const handleProfile: THREE.Vector2[] = [
    new THREE.Vector2(0.01, 0.78),
    new THREE.Vector2(0.102, 0.785),
    new THREE.Vector2(0.112, 0.84),
    new THREE.Vector2(0.126, 0.98),
    new THREE.Vector2(0.136, 1.15),
    new THREE.Vector2(0.132, 1.28),
    new THREE.Vector2(0.112, 1.36),
    new THREE.Vector2(0.01, 1.37),
  ];
  const handleGeo = register(new THREE.LatheGeometry(handleProfile, 36));
  const handleMesh = new THREE.Mesh(handleGeo, handleMat);
  handleGroup.add(handleMesh);

  // Rounded brass butt-cap finial at handle tip
  const capProfile: THREE.Vector2[] = [
    new THREE.Vector2(0.01, 1.355),
    new THREE.Vector2(0.114, 1.36),
    new THREE.Vector2(0.112, 1.405),
    new THREE.Vector2(0.088, 1.445),
    new THREE.Vector2(0.045, 1.468),
    new THREE.Vector2(0.006, 1.474),
  ];
  const capGeo = register(new THREE.LatheGeometry(capProfile, 32));
  const capMesh = new THREE.Mesh(capGeo, brassMat);
  handleGroup.add(capMesh);

  // Resting reading pose: angled slightly to reveal rim thickness, inner brass ring, and collar depth
  const restRot = { x: 0.22, y: -0.28, z: 0.02 };
  poseGroup.rotation.set(restRot.x, restRot.y, restRot.z);

  const dispose = () => {
    geometries.forEach((g) => g.dispose());
    materials.forEach((m) => m.dispose());
    woodTex.dispose();
  };

  return { root, poseGroup, restRot, dispose };
}

/** Clean matching SVG fallback (used when WebGL is unavailable, e.g. jsdom tests). */
function FallbackLoupeSVG({ size, isDark }: { size: number; isDark: boolean }) {
  const rim = isDark ? "#8ea4ba" : "#26384b";
  const brass = isDark ? "#e0b267" : "#ba863c";
  const wood = isDark ? "#a36d4a" : "#704229";
  return (
    <svg width={size} height={size} viewBox="0 0 36 36" fill="none" aria-hidden="true">
      <line x1="21.5" y1="21.5" x2="25.2" y2="25.2" stroke={brass} strokeWidth="4.2" strokeLinecap="butt" />
      <line x1="24.8" y1="24.8" x2="31.2" y2="31.2" stroke={wood} strokeWidth="4.8" strokeLinecap="round" />
      <circle cx="14.5" cy="14.5" r="8.8" fill={isDark ? "#6da6cc2e" : "#8ec2e042"} stroke={rim} strokeWidth="3.2" />
      <circle cx="14.5" cy="14.5" r="6.8" stroke={brass} strokeWidth="0.9" />
      <path d="M10.3 12.2A5.2 5.2 0 0 1 14 9.5" stroke="#ffffff" strokeWidth="1.4" strokeLinecap="round" opacity="0.8" />
    </svg>
  );
}

export function MagnifierIcon3D({ size = 34, hovered = false, className = "" }: MagnifierIcon3DProps) {
  const theme = useAppStore((s) => s.theme);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const hoveredRef = useRef(hovered);
  const triggerAnimRef = useRef<(() => void) | null>(null);
  const [webglFailed, setWebglFailed] = useState(false);

  hoveredRef.current = hovered;

  useEffect(() => {
    triggerAnimRef.current?.();
  }, [hovered]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || webglFailed) return;

    const isDark = theme === "dark";
    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({
        canvas,
        alpha: true,
        antialias: true,
        powerPreference: "high-performance",
        preserveDrawingBuffer: true,
      });
    } catch {
      setWebglFailed(true);
      return;
    }

    // Crisp HiDPI / Retina rendering: minimum 2x physical pixels on tiny control icons
    const ratio = Math.max(2, Math.min(window.devicePixelRatio || 1, 3));
    renderer.setPixelRatio(ratio);
    renderer.setSize(size, size, false);
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = isDark ? 1.18 : 1.12;
    renderer.setClearColor(0x000000, 0);

    const scene = new THREE.Scene();
    const envRT = buildStudioEnvironment(renderer, isDark);
    scene.environment = envRT.texture;

    // Orthographic camera keeps silhouette scale exact with generous margin on all 4 sides
    const half = 1.08;
    const camera = new THREE.OrthographicCamera(-half, half, half, -half, 0.1, 20);
    camera.position.set(0.06, 0.04, 5);
    camera.lookAt(0, 0, 0);

    // Broad key + controlled fill + cool rim
    const hemi = new THREE.HemisphereLight(isDark ? 0xddeeff : 0xf7fbff, isDark ? 0x3b2d22 : 0x5c4330, isDark ? 0.9 : 1.05);
    scene.add(hemi);

    const keyLight = new THREE.DirectionalLight(0xfff7ec, isDark ? 2.4 : 2.3);
    keyLight.position.set(-3.2, 4.2, 5.2);
    scene.add(keyLight);

    const warmFill = new THREE.DirectionalLight(0xffd4a3, isDark ? 1.15 : 1.05);
    warmFill.position.set(4.0, -2.2, 3.0);
    scene.add(warmFill);

    const rimLight = new THREE.DirectionalLight(0x9ac8f0, isDark ? 1.6 : 1.3);
    rimLight.position.set(1.5, 4.0, -4.0);
    scene.add(rimLight);

    const assembly = buildMagnifierAssembly(isDark);
    scene.add(assembly.root);

    const reducedMotion =
      typeof window !== "undefined" &&
      window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;

    let rafId = 0;
    let curX = assembly.restRot.x;
    let curY = assembly.restRot.y;
    let curZ = assembly.restRot.z;
    let curScale = 1.0;

    const renderFrame = () => {
      renderer.render(scene, camera);
    };

    // Draw initial crisp frame immediately (stationary icons reuse this buffer with zero idle GPU burn)
    renderFrame();

    const step = () => {
      const targetX = hoveredRef.current && !reducedMotion ? assembly.restRot.x - 0.16 : assembly.restRot.x;
      const targetY = hoveredRef.current && !reducedMotion ? assembly.restRot.y + 0.56 : assembly.restRot.y;
      const targetZ = hoveredRef.current && !reducedMotion ? assembly.restRot.z - 0.08 : assembly.restRot.z;
      const targetScale = hoveredRef.current && !reducedMotion ? 1.05 : 1.0;

      const lerp = 0.16;
      curX += (targetX - curX) * lerp;
      curY += (targetY - curY) * lerp;
      curZ += (targetZ - curZ) * lerp;
      curScale += (targetScale - curScale) * lerp;

      assembly.poseGroup.rotation.set(curX, curY, curZ);
      assembly.poseGroup.scale.setScalar(curScale);
      renderFrame();

      const done =
        Math.abs(targetX - curX) < 0.002 &&
        Math.abs(targetY - curY) < 0.002 &&
        Math.abs(targetZ - curZ) < 0.002 &&
        Math.abs(targetScale - curScale) < 0.002;

      if (!done) {
        rafId = requestAnimationFrame(step);
      } else {
        rafId = 0;
      }
    };

    triggerAnimRef.current = () => {
      if (reducedMotion) return;
      if (!rafId) rafId = requestAnimationFrame(step);
    };

    return () => {
      if (rafId) cancelAnimationFrame(rafId);
      triggerAnimRef.current = null;
      assembly.dispose();
      envRT.dispose();
      renderer.dispose();
    };
  }, [theme, size, webglFailed]);

  if (webglFailed) {
    return (
      <span
        className={`inline-flex items-center justify-center shrink-0 ${className}`}
        style={{ width: size, height: size }}
      >
        <FallbackLoupeSVG size={size} isDark={theme === "dark"} />
      </span>
    );
  }

  return (
    <canvas
      ref={canvasRef}
      width={size}
      height={size}
      aria-hidden="true"
      className={`block shrink-0 ${className}`}
      style={{ width: size, height: size }}
    />
  );
}
