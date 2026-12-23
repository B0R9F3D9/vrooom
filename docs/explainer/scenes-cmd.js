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

/* Chapter 4: TokenChunk Slabs, Baked Function Pointers, Direct-Threaded Tail Calls & Lock-Free Submit/Descriptors */

(function () {
  "use strict";

  const { PALETTE, HEX_STR } = window.VrooomExplainer;

  const scenes = {
    // 4.1 Recording into 64B-Aligned 128 KiB TokenChunk Slabs
    "token-slabs": {
      kicker: "SCENE 4.1 · COMMAND RECORDING",
      title: "64-Byte-Aligned 128 KiB TokenChunk Slabs",
      subtitle: "vkCmd* packs 16B headers + inline POD payloads with zero per-call malloc",
      camera: { theta: 0.56, phi: 1.02, radius: 13.8, target: [0, 1.4, 0] },
      legend: [
        { color: HEX_STR.sky, label: "128 KiB AlignedTokenSlab" },
        { color: HEX_STR.lavender, label: "16B TokenHeader (FnPtr + Len)" },
        { color: HEX_STR.mint, label: "Inline POD Payload" },
        { color: HEX_STR.rose, label: "CP_END_SLAB_FN Sentinel" },
      ],
      build(root, kit) {
        // Primary slab rail & chained overflow slab rail
        const slab1 = kit.makeBlock(8.4, 0.34, 2.2, PALETTE.sky, { roughness: 0.5 });
        slab1.position.set(0, 0.22, -1.35);
        root.add(slab1);
        const s1Lbl = kit.makeLabel("Slab 0 (128 KiB, align 64B)", { scale: 0.011 });
        s1Lbl.position.set(-2.5, 1.85, -2.55);
        root.add(s1Lbl);

        const slab2 = kit.makeBlock(8.4, 0.34, 2.2, PALETTE.skyDeep, { roughness: 0.5 });
        slab2.position.set(0, 0.22, 1.85);
        root.add(slab2);
        const s2Lbl = kit.makeLabel("Chained Slab 1 (Auto on Overflow)", { scale: 0.011 });
        s2Lbl.position.set(1.8, 0.9, 3.45);
        root.add(s2Lbl);

        // Chain bridge arrow between Slab 0 end and Slab 1 start
        const chainTube = kit.makeTube(
          [
            new THREE.Vector3(3.9, 0.65, -1.35),
            new THREE.Vector3(4.8, 1.15, 0.25),
            new THREE.Vector3(-4.0, 1.15, 0.55),
            new THREE.Vector3(-3.8, 0.65, 1.85),
          ],
          0.075,
          PALETTE.butter,
          { transparent: true, opacity: 0.7 }
        );
        root.add(chainTube.mesh);

        // 8 Token bricks (each has lavender 16B Header + mint POD payload)
        const bricks = [];
        const slots = [
          { x: -3.2, z: -1.35, w: 1.35 },
          { x: -1.65, z: -1.35, w: 1.45 },
          { x: 0.0, z: -1.35, w: 1.55 },
          { x: 1.65, z: -1.35, w: 1.45 },
          { x: -3.2, z: 1.85, w: 1.45 },
          { x: -1.5, z: 1.85, w: 1.6 },
          { x: 0.2, z: 1.85, w: 1.4 },
        ];
        slots.forEach((sl, idx) => {
          const g = new THREE.Group();
          const hdr = kit.makeBlock(0.42, 0.82, 1.35, PALETTE.lavender);
          hdr.position.set(-sl.w / 2 + 0.21, 0.82, 0);
          const pod = kit.makeBlock(sl.w - 0.44, 0.72, 1.35, PALETTE.mint);
          pod.position.set(0.21, 0.77, 0);
          g.add(hdr, pod);
          g.position.set(sl.x, 0, sl.z);
          root.add(g);
          bricks.push({ group: g, targetX: sl.x, targetZ: sl.z, idx });
        });

        // Glowing rose sentinel caps sitting immediately after last token
        const sent1 = kit.makeBlock(0.55, 0.9, 1.4, PALETTE.rose, {
          emissive: PALETTE.roseDeep,
          emissiveIntensity: 0.3,
        });
        sent1.position.set(3.35, 0.85, -1.35);
        const sent2 = sent1.clone();
        sent2.position.set(1.55, 0.85, 1.85);
        root.add(sent1, sent2);

        return {
          update(elapsed) {
            const count = (elapsed * 1.4) % (bricks.length + 2.5);
            bricks.forEach((b, i) => {
              const drop = Math.min(1, Math.max(0, count - i));
              b.group.visible = drop > 0.01;
              // Ease from floating above down onto the slab
              const ease = 1 - Math.pow(1 - drop, 3);
              b.group.position.set(
                b.targetX,
                (1 - ease) * 3.4,
                b.targetZ
              );
            });

            sent1.position.y = 0.85 + Math.sin(elapsed * 3) * 0.06;
            sent2.position.y = 0.85 + Math.cos(elapsed * 3) * 0.06;
          },
        };
      },
    },

    // 4.2 Baking Function Pointers at Record Time
    "baked-fnptrs": {
      kicker: "SCENE 4.2 · BAKED FUNCTION POINTERS",
      title: "Resolve Once at Record Time: Zero match(opcode) on Replay",
      subtitle: "CP_DISPATCH_TABLE[opcode] stamps a raw CmdFnPtr straight into TokenHeader",
      camera: { theta: 0.52, phi: 1.04, radius: 13.8, target: [0, 1.5, 0] },
      legend: [
        { color: HEX_STR.peach, label: "Incoming vkCmd* Call" },
        { color: HEX_STR.lavender, label: "CP_DISPATCH_TABLE Stamp Gate" },
        { color: HEX_STR.butter, label: "Baked CmdFnPtr Badge" },
        { color: HEX_STR.mint, label: "Ready-to-Jump Token" },
      ],
      build(root, kit) {
        // Conveyor deck
        const belt = kit.makeBlock(11.6, 0.22, 2.6, PALETTE.slateLight);
        belt.position.y = 0.12;
        root.add(belt);

        // Central Lavender Lookup & Stamp Arch (CP_DISPATCH_TABLE)
        const pillarL = kit.makeBlock(0.7, 3.0, 0.6, PALETTE.lavender);
        pillarL.position.set(0, 1.6, -1.6);
        const pillarR = kit.makeBlock(0.7, 3.0, 0.6, PALETTE.lavender);
        pillarR.position.set(0, 1.6, 1.6);
        const topBar = kit.makeBlock(1.4, 0.7, 3.9, PALETTE.lavenderDeep);
        topBar.position.set(0, 3.1, 0);
        root.add(pillarL, pillarR, topBar);

        const gateLbl = kit.makeLabel("CP_DISPATCH_TABLE[opcode]", { scale: 0.0118 });
        gateLbl.position.set(0, 4.05, 0);
        root.add(gateLbl);

        // Golden stamp piston moving vertically inside the arch
        const piston = kit.makeBlock(0.85, 0.45, 1.8, PALETTE.butter, {
          emissive: PALETTE.butterDeep,
          emissiveIntensity: 0.25,
        });
        piston.position.set(0, 2.35, 0);
        root.add(piston);

        const inLbl = kit.makeLabel("vkCmdBindPipeline / vkCmdDraw", { scale: 0.0108 });
        inLbl.position.set(-3.8, 2.1, 0);
        const outLbl = kit.makeLabel("Header.handler = 0x7f..fn()", { scale: 0.0108 });
        outLbl.position.set(3.8, 2.1, 0);
        root.add(inLbl, outLbl);

        // 5 Command blocks gliding left -> right, getting stamped with a golden CmdFnPtr badge at x=0!
        const items = [];
        for (let i = 0; i < 5; i++) {
          const g = new THREE.Group();
          const body = kit.makeBlock(1.15, 0.75, 1.3, PALETTE.peach);
          body.position.y = 0.62;
          const badge = kit.makeBlock(0.52, 0.22, 0.95, PALETTE.butter, {
            emissive: PALETTE.butterDeep,
            emissiveIntensity: 0.3,
          });
          badge.position.set(0, 1.12, 0);
          badge.visible = false;
          g.add(body, badge);
          root.add(g);
          items.push({ group: g, body, badge, off: i / 5 });
        }

        return {
          update(elapsed) {
            let anyUnderGate = false;
            items.forEach((it) => {
              const p = (elapsed * 0.28 + it.off) % 1.0;
              const x = -5.2 + p * 10.4;
              it.group.position.x = x;

              if (Math.abs(x) < 0.55) anyUnderGate = true;
              const stamped = x > 0.05;
              it.badge.visible = stamped;
              it.body.material.color.setHex(stamped ? PALETTE.mint : PALETTE.peach);
            });

            const targetPistonY = anyUnderGate ? 1.48 : 2.35;
            piston.position.y += (targetPistonY - piston.position.y) * 0.28;
          },
        };
      },
    },

    // 4.3 Direct-Threaded Bounded Tail-Call Execution
    "tail-calls": {
      kicker: "SCENE 4.3 · DIRECT-THREADED TAIL CALLS",
      title: "Handler-to-Handler Jumps & Bounded Trampoline Budget",
      subtitle: "Each handler tail-jumps straight into the next until budget hits 0, then bounces cleanly",
      camera: { theta: 0.6, phi: 0.96, radius: 14.5, target: [0, 1.7, 0] },
      controls: [
        {
          id: "speed",
          type: "segment",
          options: [
            { label: "Normal Pace", value: 1.0, active: true },
            { label: "Turbo Replay (2.5×)", value: 2.5 },
            { label: "Slow Motion (0.4×)", value: 0.4 },
          ],
        },
      ],
      legend: [
        { color: HEX_STR.lavender, label: "Handler Function Islands" },
        { color: HEX_STR.mint, label: "Direct Tail-Call Arc (budget - 1)" },
        { color: HEX_STR.butter, label: "Trampoline Bounce Pad (budget == 0)" },
        { color: HEX_STR.rose, label: "CP_END_SLAB_FN (Return null)" },
      ],
      build(root, kit) {
        // 5 handler islands arranged in a gentle arc + a trampoline pad in front
        const handlers = [
          { x: -4.2, z: -1.6, name: "BindPipeline", color: PALETTE.lavender },
          { x: -2.1, z: -2.5, name: "BindDescSets", color: PALETTE.sky },
          { x: 0.0, z: -2.7, name: "PushConst", color: PALETTE.mint },
          { x: 2.1, z: -2.5, name: "SetViewport", color: PALETTE.peach },
          { x: 4.2, z: -1.6, name: "Draw!", color: PALETTE.lavenderDeep },
        ];

        const islands = [];
        handlers.forEach((h) => {
          const pad = kit.makeBlock(1.45, 0.72, 1.45, h.color);
          pad.position.set(h.x, 0.4, h.z);
          root.add(pad);
          const lbl = kit.makeLabel(h.name, { scale: 0.0108 });
          lbl.position.set(h.x, 1.4, h.z);
          root.add(lbl);
          islands.push({ pad, pos: new THREE.Vector3(h.x, 1.05, h.z) });
        });

        // Trampoline bounce pad at center-front (budget == 0 resets stack!)
        const tramp = kit.makeBlock(2.8, 0.48, 1.8, PALETTE.butter, {
          emissive: PALETTE.butterDeep,
          emissiveIntensity: 0.2,
        });
        tramp.position.set(0, 0.3, 2.2);
        root.add(tramp);
        const trampLbl = kit.makeLabel("Trampoline (Reset Stack Budget)", { scale: 0.0112 });
        trampLbl.position.set(0, 1.25, 3.35);
        root.add(trampLbl);

        // Glowing direct-threaded hop curves between adjacent handlers + bounce arc to trampoline
        const hops = [];
        for (let i = 0; i < islands.length - 1; i++) {
          const a = islands[i].pos;
          const b = islands[i + 1].pos;
          const mid = a.clone().lerp(b, 0.5);
          mid.y += 1.45;
          const { mesh, curve } = kit.makeTube([a, mid, b], 0.06, PALETTE.mint, {
            transparent: true,
            opacity: 0.6,
          });
          root.add(mesh);
          hops.push(curve);
        }

        // Bounce arc from last handler -> trampoline -> first handler
        const bounceCurve1 = kit.makeTube(
          [
            islands[4].pos,
            new THREE.Vector3(2.8, 2.6, 0.8),
            new THREE.Vector3(0, 0.9, 2.2),
          ],
          0.07,
          PALETTE.butter,
          { transparent: true, opacity: 0.65 }
        );
        const bounceCurve2 = kit.makeTube(
          [
            new THREE.Vector3(0, 0.9, 2.2),
            new THREE.Vector3(-2.8, 2.6, 0.8),
            islands[0].pos,
          ],
          0.07,
          PALETTE.butter,
          { transparent: true, opacity: 0.65 }
        );
        root.add(bounceCurve1.mesh, bounceCurve2.mesh);
        hops.push(bounceCurve1.curve, bounceCurve2.curve);

        // The Execution Comet (PC pointer)
        const comet = kit.makeOrb(0.36, PALETTE.rose, {
          emissive: PALETTE.roseDeep,
          emissiveIntensity: 0.45,
        });
        root.add(comet);

        // Floating Stack-Budget gauge rings (4 stacked rings showing countdown)
        const budgetRings = [];
        for (let i = 0; i < 4; i++) {
          const r = new THREE.Mesh(
            new THREE.TorusGeometry(0.48, 0.06, 8, 24),
            kit.makeMat(PALETTE.mint)
          );
          r.rotation.x = Math.PI / 2;
          r.position.set(0, 2.4 + i * 0.28, -0.3);
          root.add(r);
          budgetRings.push(r);
        }
        const bLbl = kit.makeLabel("Tail Budget", { scale: 0.0102 });
        bLbl.position.set(0, 3.8, -0.3);
        root.add(bLbl);

        let speedMul = 1.0;
        let phase = 0;

        return {
          onControl(id, val) {
            if (id === "speed") speedMul = val;
          },
          update(_elapsed, dt) {
            phase = (phase + dt * 1.15 * speedMul) % hops.length;
            const seg = Math.floor(phase);
            const frac = phase - seg;
            const pos = hops[seg].getPointAt(frac);
            comet.position.copy(pos);

            // Pulse active handler island
            islands.forEach((isl, idx) => {
              const hot = seg === idx || (seg === idx - 1 && frac > 0.75);
              isl.pad.position.y += ((hot ? 0.62 : 0.4) - isl.pad.position.y) * 0.25;
            });

            // Trampoline spring animation when comet hits segment 4/5
            const bouncing = (seg === 4 && frac > 0.8) || (seg === 5 && frac < 0.25);
            tramp.scale.y += ((bouncing ? 0.68 : 1.0) - tramp.scale.y) * 0.3;

            // Budget rings count down 4 -> 3 -> 2 -> 1 -> 0 -> refill on trampoline!
            const rem = seg < 4 ? 4 - seg : seg === 4 ? 0 : 4;
            budgetRings.forEach((r, i) => {
              r.visible = i < rem;
              r.material.color.setHex(rem <= 1 ? PALETTE.rose : PALETTE.mint);
            });
          },
        };
      },
    },

    // 4.4 Lock-Free Descriptors (ConcurrentSlab) & Submit Ring
    "lockfree-submit": {
      kicker: "SCENE 4.4 · ZERO-LOCK SUBMIT & DESCRIPTORS",
      title: "Lock-Free ConcurrentSlab & 2048-Slot Submit Ring",
      subtitle: "Zero pool mutexes on descriptor updates and Dekker-guarded CP wakeups",
      camera: { theta: 0.68, phi: 0.98, radius: 14.0, target: [0, 1.4, 0] },
      legend: [
        { color: HEX_STR.mint, label: "ConcurrentSlab (Lock-Free Acquire Loads)" },
        { color: HEX_STR.sky, label: "2048-Slot Submit Ring" },
        { color: HEX_STR.butter, label: "Command Processor (cp_sleeping)" },
        { color: HEX_STR.lavender, label: "App Threads (Zero Mutex Wait)" },
      ],
      build(root, kit) {
        // Left: Chunked ConcurrentSlab (3 chunk shelves with glowing green lock-free lanes)
        const slabGroup = new THREE.Group();
        slabGroup.position.set(-3.4, 0, 0);
        root.add(slabGroup);

        for (let c = 0; c < 3; c++) {
          const shelf = kit.makeBlock(3.2, 0.36, 1.35, PALETTE.mint);
          shelf.position.set(0, 0.35 + c * 0.95, 0);
          slabGroup.add(shelf);
          for (let s = 0; s < 4; s++) {
            const slot = kit.makeBlock(0.55, 0.32, 0.85, PALETTE.sky);
            slot.position.set(-1.1 + s * 0.74, 0.68 + c * 0.95, 0);
            slabGroup.add(slot);
          }
        }
        const csLbl = kit.makeLabel("ConcurrentSlab (0 Locks · 24b Gen)", { scale: 0.0108 });
        csLbl.position.set(-3.4, 3.45, 0);
        root.add(csLbl);

        // Right: Circular 2048-slot Submit Ring around the CP core
        const ringCenter = new THREE.Vector3(2.8, 0.9, 0);
        const submitTorus = new THREE.Mesh(
          new THREE.TorusGeometry(2.35, 0.22, 14, 48),
          kit.makeMat(PALETTE.sky, { roughness: 0.38 })
        );
        submitTorus.rotation.x = Math.PI / 2;
        submitTorus.position.copy(ringCenter);
        root.add(submitTorus);

        const cpCore = kit.makeBlock(1.45, 1.75, 1.45, PALETTE.butter, {
          emissive: PALETTE.butterDeep,
          emissiveIntensity: 0.2,
        });
        cpCore.position.set(2.8, 1.05, 0);
        root.add(cpCore);

        const cpLbl = kit.makeLabel("CP Thread (Dekker Wake)", { scale: 0.011 });
        cpLbl.position.set(2.8, 2.6, 0);
        root.add(cpLbl);

        const ringLbl = kit.makeLabel("SUBMIT_RING_CAP = 2048", { scale: 0.0108 });
        ringLbl.position.set(2.8, 0.55, 3.15);
        root.add(ringLbl);

        // Orbiting submission capsules on the ring
        const capsules = [];
        for (let i = 0; i < 8; i++) {
          const cap = kit.makeBlock(0.45, 0.45, 0.45, PALETTE.lavender);
          root.add(cap);
          capsules.push({ mesh: cap, a: (i / 8) * Math.PI * 2 });
        }

        // Fast-zipping descriptor lookup beams darting into ConcurrentSlab
        const readers = [];
        for (let i = 0; i < 4; i++) {
          const orb = kit.makeOrb(0.22, PALETTE.peach);
          root.add(orb);
          readers.push({ mesh: orb, lane: i % 3, off: i * 0.27 });
        }

        return {
          update(elapsed) {
            capsules.forEach((c, i) => {
              const a = c.a + elapsed * 0.72;
              c.mesh.position.set(
                ringCenter.x + Math.cos(a) * 2.35,
                ringCenter.y + 0.35 + Math.sin(elapsed * 3 + i) * 0.08,
                ringCenter.z + Math.sin(a) * 2.35
              );
              c.mesh.rotation.y = -a;
            });

            cpCore.rotation.y = elapsed * 0.5;

            readers.forEach((r) => {
              const p = (elapsed * 0.9 + r.off) % 1.0;
              const z = 3.2 - p * 3.2;
              r.mesh.position.set(-4.3 + r.lane * 0.9, 0.75 + r.lane * 0.95, z);
            });
          },
        };
      },
    },
  };

  window.VrooomExplainer.initPage({ scenes });
})();
