/*
 * Copyright 2026 Google LLC
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     https://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/* Chapter 1: Meet VROOOM, Threads & Waves, 2x2 Quads, and Driver Architecture */

(function () {
  "use strict";

  const { PALETTE, HEX_STR } = window.VrooomExplainer;

  const scenes = {
    // 1.1 Meet VROOOM: A CPU wearing a GPU trench coat
    "meet-vrooom": {
      kicker: "SCENE 1.1 · OVERVIEW",
      title: "A Multicore CPU Wearing a GPU Trench Coat",
      subtitle: "Pre-allocated pools & four software GPU engines on one die",
      camera: { theta: 0.72, phi: 1.04, radius: 12.8, target: [0, 1.5, 0] },
      legend: [
        { color: HEX_STR.lavender, label: "Command Processor" },
        { color: HEX_STR.peach, label: "Geometry Engine" },
        { color: HEX_STR.sky, label: "Super-Tile Raster" },
        { color: HEX_STR.mint, label: "Compute & JIT" },
        { color: HEX_STR.butter, label: "Bounded Pool Ring" },
      ],
      build(root, kit) {
        // CPU package base
        const base = kit.makeBlock(7.2, 0.45, 7.2, PALETTE.slateLight, {
          roughness: 0.65,
        });
        base.position.y = 0.25;
        root.add(base);

        // Golden pin rim
        const pinRim = new THREE.Mesh(
          new THREE.TorusGeometry(4.6, 0.09, 12, 64),
          kit.makeMat(PALETTE.butter, { emissive: PALETTE.butterDeep, emissiveIntensity: 0.2 })
        );
        pinRim.rotation.x = Math.PI / 2;
        pinRim.position.y = 0.25;
        root.add(pinRim);

        // Four GPU-style engine towers rising from the CPU die
        const engines = [
          { x: -1.7, z: -1.7, color: PALETTE.lavender, label: "CP Thread", h: 1.8 },
          { x: 1.7, z: -1.7, color: PALETTE.peach, label: "Geometry", h: 2.1 },
          { x: -1.7, z: 1.7, color: PALETTE.sky, label: "Super-Tile", h: 2.4 },
          { x: 1.7, z: 1.7, color: PALETTE.mint, label: "Cranelift JIT", h: 1.9 },
        ];

        const towers = [];
        engines.forEach((e) => {
          const g = new THREE.Group();
          const b = kit.makeBlock(2.4, e.h, 2.4, e.color);
          b.position.y = 0.48 + e.h / 2;
          g.add(b);
          const lbl = kit.makeLabel(e.label, { scale: 0.0125 });
          lbl.position.set(0, 0.9 + e.h, 0);
          g.add(lbl);
          g.position.set(e.x, 0, e.z);
          root.add(g);
          towers.push({ group: g, baseH: e.h });
        });

        // Floating Vulkan crystal prism hovering at the center
        const crystal = new THREE.Mesh(
          new THREE.OctahedronGeometry(0.95, 0),
          kit.makeMat(PALETTE.rose, {
            roughness: 0.22,
            metalness: 0.12,
            emissive: PALETTE.roseDeep,
            emissiveIntensity: 0.22,
          })
        );
        crystal.position.set(0, 3.6, 0);
        crystal.castShadow = true;
        root.add(crystal);

        const titleLbl = kit.makeLabel("Vulkan 1.4 ICD", { scale: 0.013 });
        titleLbl.position.set(0, 4.95, 0);
        root.add(titleLbl);

        // Orbiting bounded-pool tokens ("No OOM in VROOOM")
        const tokens = [];
        const tokenColors = [
          PALETTE.mint,
          PALETTE.sky,
          PALETTE.lavender,
          PALETTE.peach,
          PALETTE.butter,
        ];
        for (let i = 0; i < 12; i++) {
          const t = kit.makeBlock(0.42, 0.42, 0.42, tokenColors[i % tokenColors.length]);
          root.add(t);
          tokens.push({ mesh: t, angle: (i / 12) * Math.PI * 2 });
        }

        return {
          update(elapsed) {
            crystal.rotation.y = elapsed * 0.85;
            crystal.rotation.z = Math.sin(elapsed * 0.7) * 0.18;
            crystal.position.y = 3.6 + Math.sin(elapsed * 1.8) * 0.24;

            towers.forEach((tw, i) => {
              tw.group.position.y = Math.sin(elapsed * 1.4 + i * 1.3) * 0.08;
            });

            tokens.forEach((tk, i) => {
              const a = tk.angle + elapsed * 0.45;
              tk.mesh.position.set(
                Math.cos(a) * 4.6,
                0.7 + Math.sin(elapsed * 2.2 + i) * 0.22,
                Math.sin(a) * 4.6
              );
              tk.mesh.rotation.y = -a;
              tk.mesh.rotation.x = elapsed * 0.6 + i;
            });
          },
        };
      },
    },

    // 1.2 Threads vs Waves (Interactive W = 4 / 16 / 64)
    "threads-and-waves": {
      kicker: "SCENE 1.2 · WIDE-WAVE SIMD",
      title: "Logical GPU Waves on CPU Threads",
      subtitle: "Toggle W = 4, 16, or 64 to see 2x2 quad strips march in lockstep",
      camera: { theta: 0.65, phi: 0.98, radius: 13.8, target: [0, 1.3, 0] },
      controls: [
        {
          id: "waveWidth",
          type: "segment",
          options: [
            { label: "W = 4 (1 quad)", value: 4 },
            { label: "W = 16 (4x4)", value: 16 },
            { label: "W = 64 (8x8 tile)", value: 64, active: true },
          ],
        },
      ],
      legend: [
        { color: HEX_STR.mint, label: "Active Pixel Lane" },
        { color: HEX_STR.lavender, label: "Helper Lane (for dFdx/dFdy)" },
        { color: HEX_STR.sky, label: "128-bit F32X4 Strip (2x2 Quad)" },
        { color: HEX_STR.peach, label: "SIMD Execution Gate" },
      ],
      build(root, kit) {
        // Execution gate arch
        const gateLeft = kit.makeBlock(0.45, 3.2, 0.5, PALETTE.peach);
        gateLeft.position.set(0, 1.6, -4.4);
        const gateRight = kit.makeBlock(0.45, 3.2, 0.5, PALETTE.peach);
        gateRight.position.set(0, 1.6, 4.4);
        const gateTop = kit.makeBlock(0.55, 0.55, 9.3, PALETTE.peach);
        gateTop.position.set(0, 3.2, 0);
        root.add(gateLeft, gateRight, gateTop);

        const gateLbl = kit.makeLabel("Cranelift F32X4 SIMD Gate", { scale: 0.0125 });
        gateLbl.position.set(0, 4.15, 0);
        root.add(gateLbl);

        // Conveyor track
        const track = kit.makeBlock(11.5, 0.16, 8.2, PALETTE.slateLight, { roughness: 0.7 });
        track.position.y = 0.08;
        root.add(track);

        const waveHolder = new THREE.Group();
        root.add(waveHolder);

        let waveWidth = 64;
        let stripGroups = [];

        function rebuildWave(w) {
          waveWidth = w;
          while (waveHolder.children.length) {
            waveHolder.remove(waveHolder.children[0]);
          }
          stripGroups = [];

          // Number of 2x2 quads = w / 4, arranged in an MxM grid of quads
          const qSide = w === 4 ? 1 : w === 16 ? 2 : 4;
          const cellSize = w === 4 ? 1.1 : w === 16 ? 0.78 : 0.52;
          const quadGap = cellSize * 0.42;
          const step = cellSize * 2 + quadGap;
          const offset = ((qSide - 1) * step) / 2;

          for (let qz = 0; qz < qSide; qz++) {
            for (let qx = 0; qx < qSide; qx++) {
              const qGroup = new THREE.Group();
              const cx = qx * step - offset;
              const cz = qz * step - offset;

              // Sky-blue tray holding this 4-lane SIMD strip (2x2 quad)
              const tray = kit.makeBlock(
                cellSize * 2.15,
                0.16,
                cellSize * 2.15,
                PALETTE.sky,
                { opacity: 0.88, transparent: true }
              );
              tray.position.y = 0.28;
              qGroup.add(tray);

              // 4 pixel lanes inside the quad
              for (let lz = 0; lz < 2; lz++) {
                for (let lx = 0; lx < 2; lx++) {
                  const gx = qx * 2 + lx;
                  const gz = qz * 2 + lz;
                  // Make top-right diagonal edge show helper lanes on W>=16
                  const isHelper =
                    w >= 16 && gx + gz > qSide * 2 + (w === 64 ? 1 : 0);
                  const lane = kit.makeBlock(
                    cellSize * 0.82,
                    cellSize * 0.85,
                    cellSize * 0.82,
                    isHelper ? PALETTE.lavender : PALETTE.mint
                  );
                  lane.position.set(
                    (lx - 0.5) * cellSize * 0.96,
                    0.38 + cellSize * 0.44,
                    (lz - 0.5) * cellSize * 0.96
                  );
                  qGroup.add(lane);
                }
              }

              qGroup.position.set(cx, 0, cz);
              waveHolder.add(qGroup);
              stripGroups.push({ group: qGroup, baseX: cx, idx: stripGroups.length });
            }
          }
        }

        let widthLbl = null;
        function setWidthLabel(w) {
          if (widthLbl) root.remove(widthLbl);
          const strips = w / 4;
          widthLbl = kit.makeLabel(`W = ${w} (${strips} × F32X4 strip${strips > 1 ? "s" : ""})`, {
            scale: 0.012,
          });
          widthLbl.position.set(-3.4, 2.7, 0);
          root.add(widthLbl);
        }

        rebuildWave(64);
        setWidthLabel(64);

        return {
          onControl(id, val) {
            if (id === "waveWidth") {
              rebuildWave(val);
              setWidthLabel(val);
            }
          },
          update(elapsed) {
            // Smoothly glide the entire wave through the SIMD gate in lockstep
            const cycle = ((elapsed * 0.32) % 1.0);
            const xShift = -4.2 + cycle * 8.4;
            waveHolder.position.x = xShift;

            // Pop each strip slightly as its X crosses the SIMD gate at x=0
            stripGroups.forEach((s) => {
              const worldX = xShift + s.baseX;
              const dist = Math.abs(worldX);
              const boost = Math.max(0, 1 - dist / 1.2);
              s.group.position.y = boost * 0.55;
            });

            widthLbl.position.y = 2.7 + Math.sin(elapsed * 2) * 0.08;
          },
        };
      },
    },

    // 1.3 2x2 Quad Subgroups & Free Derivatives
    "quad-subgroups": {
      kicker: "SCENE 1.3 · 2×2 QUAD SUBGROUPS",
      title: "Four Pixels, One 128-Bit Register",
      subtitle: "dFdx and dFdy happen right inside a single F32X4 vector",
      camera: { theta: 0.58, phi: 0.96, radius: 10.6, target: [0, 1.3, 0] },
      legend: [
        { color: HEX_STR.mint, label: "Quad Lanes (0..3)" },
        { color: HEX_STR.peach, label: "dFdx (Horizontal Delta)" },
        { color: HEX_STR.sky, label: "dFdy (Vertical Delta)" },
        { color: HEX_STR.butter, label: "128-bit Register Cradle" },
      ],
      build(root, kit) {
        // 128-bit register cradle platform
        const cradle = kit.makeBlock(5.4, 0.35, 5.4, PALETTE.butter, { roughness: 0.5 });
        cradle.position.y = 0.22;
        root.add(cradle);

        const regLbl = kit.makeLabel("128-bit F32X4 Subgroup (size = 4)", { scale: 0.012 });
        regLbl.position.set(0, 0.7, 3.3);
        root.add(regLbl);

        const coords = [
          { x: -1.3, z: -1.3, name: "Lane 0 (0,0)" },
          { x: 1.3, z: -1.3, name: "Lane 1 (1,0)" },
          { x: -1.3, z: 1.3, name: "Lane 2 (0,1)" },
          { x: 1.3, z: 1.3, name: "Lane 3 (1,1)" },
        ];

        const cubes = [];
        coords.forEach((c) => {
          const cube = kit.makeBlock(1.45, 1.45, 1.45, PALETTE.mint);
          cube.position.set(c.x, 1.4, c.z);
          root.add(cube);
          const l = kit.makeLabel(c.name, { scale: 0.0105 });
          l.position.set(c.x, 2.55, c.z);
          root.add(l);
          cubes.push(cube);
        });

        // Horizontal dFdx bridges (peach)
        const dxTop = kit.makePill(0.12, 1.3, PALETTE.peach, {
          emissive: PALETTE.peachDeep,
          emissiveIntensity: 0.35,
        });
        dxTop.rotation.z = Math.PI / 2;
        dxTop.position.set(0, 1.4, -1.3);
        const dxBot = dxTop.clone();
        dxBot.position.set(0, 1.4, 1.3);
        root.add(dxTop, dxBot);

        // Vertical dFdy bridges (sky)
        const dyLeft = kit.makePill(0.12, 1.3, PALETTE.sky, {
          emissive: PALETTE.skyDeep,
          emissiveIntensity: 0.35,
        });
        dyLeft.rotation.x = Math.PI / 2;
        dyLeft.position.set(-1.3, 1.4, 0);
        const dyRight = dyLeft.clone();
        dyRight.position.set(1.3, 1.4, 0);
        root.add(dyLeft, dyRight);

        const dxLbl = kit.makeLabel("dFdx = Lane1 - Lane0", { scale: 0.011 });
        dxLbl.position.set(0, 2.1, -2.55);
        const dyLbl = kit.makeLabel("dFdy = Lane2 - Lane0", { scale: 0.011 });
        dyLbl.position.set(-2.95, 2.1, 0);
        root.add(dxLbl, dyLbl);

        // Orbiting derivative orbs traveling along the bridges
        const orbX1 = kit.makeOrb(0.22, PALETTE.peach);
        const orbX2 = kit.makeOrb(0.22, PALETTE.peach);
        const orbY1 = kit.makeOrb(0.22, PALETTE.sky);
        const orbY2 = kit.makeOrb(0.22, PALETTE.sky);
        root.add(orbX1, orbX2, orbY1, orbY2);

        return {
          update(elapsed) {
            const wave = Math.sin(elapsed * 2.4);
            orbX1.position.set(wave * 0.75, 1.4, -1.3);
            orbX2.position.set(wave * 0.75, 1.4, 1.3);
            orbY1.position.set(-1.3, 1.4, wave * 0.75);
            orbY2.position.set(1.3, 1.4, wave * 0.75);

            cubes.forEach((c, i) => {
              const s = 1 + Math.sin(elapsed * 2.4 + i * 0.7) * 0.04;
              c.scale.set(s, s, s);
            });
          },
        };
      },
    },

    // 1.4 Full Driver Architecture Flow
    architecture: {
      kicker: "SCENE 1.4 · BIG PICTURE",
      title: "End-to-End VROOOM Architecture",
      subtitle: "From Vulkan API calls through CP & out-of-order workers to display",
      camera: { theta: 0.52, phi: 1.04, radius: 15.2, target: [0, 1.4, 0] },
      legend: [
        { color: HEX_STR.lavender, label: "App & ICD v7" },
        { color: HEX_STR.butter, label: "Command Processor" },
        { color: HEX_STR.peach, label: "Geometry / Binning" },
        { color: HEX_STR.sky, label: "Super-Tile Raster" },
        { color: HEX_STR.mint, label: "Compute & WSI Output" },
      ],
      build(root, kit) {
        const stages = [
          { x: -5.4, z: 0, w: 1.5, h: 1.5, d: 2.0, color: PALETTE.lavender, label: "App / vkCmd*" },
          { x: -3.2, z: 0, w: 1.1, h: 2.1, d: 2.2, color: PALETTE.rose, label: "Panic Firewall" },
          { x: -0.9, z: 0, w: 1.7, h: 1.9, d: 2.2, color: PALETTE.butter, label: "CP Thread" },
          { x: 2.1, z: -2.4, w: 1.9, h: 1.4, d: 1.5, color: PALETTE.peach, label: "Geometry" },
          { x: 2.1, z: 0, w: 1.9, h: 1.7, d: 1.5, color: PALETTE.sky, label: "Super-Tiles" },
          { x: 2.1, z: 2.4, w: 1.9, h: 1.4, d: 1.5, color: PALETTE.mint, label: "Compute CU" },
          { x: 5.2, z: 0, w: 1.4, h: 2.4, d: 3.0, color: PALETTE.mintDeep, label: "WSI / Screen" },
        ];

        stages.forEach((s) => {
          const b = kit.makeBlock(s.w, s.h, s.d, s.color);
          b.position.set(s.x, s.h / 2 + 0.1, s.z);
          root.add(b);
          const lbl = kit.makeLabel(s.label, { scale: 0.0112 });
          lbl.position.set(s.x, s.h + 0.78, s.z);
          root.add(lbl);
        });

        // Curved translucent pipes connecting stages
        const paths = [
          [new THREE.Vector3(-4.6, 0.9, 0), new THREE.Vector3(-1.0, 0.9, 0)],
          [
            new THREE.Vector3(-0.1, 1.0, 0),
            new THREE.Vector3(0.9, 1.2, -1.3),
            new THREE.Vector3(2.0, 0.9, -2.4),
          ],
          [new THREE.Vector3(-0.1, 1.0, 0), new THREE.Vector3(2.0, 1.0, 0)],
          [
            new THREE.Vector3(-0.1, 1.0, 0),
            new THREE.Vector3(0.9, 1.2, 1.3),
            new THREE.Vector3(2.0, 0.9, 2.4),
          ],
          [
            new THREE.Vector3(3.0, 0.9, -2.4),
            new THREE.Vector3(4.0, 1.1, -1.2),
            new THREE.Vector3(4.6, 1.2, 0),
          ],
          [new THREE.Vector3(3.0, 1.0, 0), new THREE.Vector3(4.6, 1.2, 0)],
          [
            new THREE.Vector3(3.0, 0.9, 2.4),
            new THREE.Vector3(4.0, 1.1, 1.2),
            new THREE.Vector3(4.6, 1.2, 0),
          ],
        ];

        const curves = [];
        paths.forEach((pts) => {
          const { mesh, curve } = kit.makeTube(pts, 0.08, PALETTE.slateLight, {
            transparent: true,
            opacity: 0.55,
          });
          root.add(mesh);
          curves.push(curve);
        });

        // Animated work packets flowing along every pipe
        const packetColors = [
          PALETTE.lavender,
          PALETTE.peach,
          PALETTE.sky,
          PALETTE.mint,
          PALETTE.peach,
          PALETTE.sky,
          PALETTE.mint,
        ];
        const packets = [];
        curves.forEach((curve, ci) => {
          for (let j = 0; j < 2; j++) {
            const p = kit.makeBlock(0.32, 0.32, 0.32, packetColors[ci]);
            root.add(p);
            packets.push({ mesh: p, curve, offset: j * 0.5 + ci * 0.13 });
          }
        });

        return {
          update(elapsed) {
            packets.forEach((pk) => {
              const t = (elapsed * 0.42 + pk.offset) % 1.0;
              const pos = pk.curve.getPointAt(t);
              pk.mesh.position.copy(pos);
              pk.mesh.rotation.y = elapsed * 2.1;
              pk.mesh.rotation.x = elapsed * 1.4;
            });
          },
        };
      },
    },
  };

  window.VrooomExplainer.initPage({ scenes });
})();
