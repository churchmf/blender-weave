import bpy
import json
import struct
import threading
import socket
import os
import traceback
import time
from pathlib import Path

from .handlers import scene, polyhaven, sketchfab, hyper3d, hunyuan3d, trellis2
from .handlers import ambientcg, polypizza, smithsonian3d
from .handlers import nodes, modifiers, camera, collections, io as io_handler
from .handlers import objects, mesh_ops, materials, uv, bake, lod
from .handlers import rigging, animation, physics, scene_tools, volumes
from .handlers import selection
from .handlers import procedural
from .handlers import perception, file_ops, viewport, lights, world
from .handlers import snapshots, render_region
from .handlers import hierarchy, drivers, custom_props, curves, particles
from .handlers import assembly

# Discovery directory — shared with MCP server
SERVERS_DIR = Path.home() / ".blenderweave" / "servers"


def discover_servers():
    """Scan for available MCP servers. Returns list of (server_id, meta_dict)."""
    print("BlenderWeave: Scanning for servers in " + str(SERVERS_DIR))
    servers = []
    if not SERVERS_DIR.exists():
        print("BlenderWeave: SERVERS_DIR does not exist")
        return servers
    
    # Get all .json files
    files = list(SERVERS_DIR.glob("*.json"))
    print(f"BlenderWeave: Found {len(files)} potential metadata files")
    
    for meta_file in files:
        try:
            # Use explicit open with encoding to be safer on Windows
            with open(str(meta_file), 'r', encoding='utf-8') as f:
                data = f.read()
            if not data:
                continue
            meta = json.loads(data)
            
            pid = meta.get("pid")
            if pid and _pid_alive(pid):
                # Valid if metadata has a TCP port or a socket exists
                if "port" in meta or meta_file.with_suffix(".sock").exists():
                    print(f"BlenderWeave: Found active server {meta_file.stem} (PID {pid})")
                    servers.append((meta_file.stem, meta))
                else:
                    print(f"BlenderWeave: Skipping server {meta_file.stem} - no port or socket")
            else:
                print(f"BlenderWeave: Skipping server {meta_file.stem} - PID {pid} not alive")
        except Exception as e:
            print(f"BlenderWeave: Error reading {meta_file}: {e}")
            pass
            
    # Sort by start time (newest first)
    servers.sort(key=lambda s: s[1].get("started", ""), reverse=True)
    return servers


def _pid_alive(pid: int) -> bool:
    """Check if a process is still running."""
    try:
        os.kill(pid, 0)
        return True
    except (OSError, ProcessLookupError, AttributeError):
        return False


def _server_label(meta: dict) -> str:
    """Human-readable label from server metadata: 'project_name (HH:MM)'."""
    cwd = meta.get("cwd", "")
    name = Path(cwd).name if cwd else "unknown"
    started = meta.get("started", "")
    time_str = ""
    if started:
        try:
            from datetime import datetime
            dt = datetime.fromisoformat(started)
            time_str = f" ({dt.strftime('%H:%M')})"
        except Exception:
            pass
    return f"{name}{time_str}"


def set_ui_status(msg: str):
    """Update the status message property in the scene."""
    try:
        def update_prop():
            if hasattr(bpy.context, "scene"):
                bpy.context.scene.blenderweave_status_msg = msg
            return None
        bpy.app.timers.register(update_prop, first_interval=0.0)
    except Exception:
        pass


class BlenderWeaveServer:
    """TCP server that listens for connections from MCP server clients."""

    def __init__(self, host="127.0.0.1", port=6000):
        self.host = host
        self.port = port
        self.state = "DISCONNECTED"
        self.socket = None 
        self.active_client = None
        self._listener_thread = None
        self._running = False
        self._lock = threading.Lock()

    def start(self):
        """Start the TCP server and listen for connections."""
        if self._running:
            return
        print(f"BlenderWeave: Starting server on {self.host}:{self.port}")
        self._running = True
        self.state = "LISTENING"
        
        self._listener_thread = threading.Thread(target=self._listen_loop, daemon=True)
        self._listener_thread.start()

    def stop(self):
        """Stop the server and close all connections."""
        print("BlenderWeave: Stopping server")
        self._running = False
        with self._lock:
            if self.active_client:
                try:
                    self.active_client.close()
                except Exception:
                    pass
                self.active_client = None
            if self.socket:
                try:
                    self.socket.close()
                except Exception:
                    pass
                self.socket = None
        self.state = "DISCONNECTED"

    def _listen_loop(self):
        """Main loop that accepts incoming MCP client connections."""
        try:
            self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self.socket.bind((self.host, self.port))
            self.socket.listen(1)
            self.socket.settimeout(1.0)
            
            print(f"BlenderWeave: Listening on {self.host}:{self.port}")
            set_ui_status(f"Listening on {self.port}")
            
            while self._running:
                try:
                    client, addr = self.socket.accept()
                    print(f"BlenderWeave: MCP Client connected from {addr}")
                    client.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    
                    with self._lock:
                        if self.active_client:
                            try:
                                self.active_client.close()
                            except Exception:
                                pass
                        self.active_client = client
                    
                    self.state = "CONNECTED"
                    set_ui_status("Client Connected")
                    
                    try:
                        self._handle_client(client)
                    except Exception as e:
                        print(f"BlenderWeave: Client handling error: {e}")
                    finally:
                        with self._lock:
                            if self.active_client == client:
                                self.active_client = None
                                self.state = "LISTENING"
                                set_ui_status(f"Listening on {self.port}")
                        try:
                            client.close()
                        except Exception:
                            pass
                        print("BlenderWeave: Client connection closed")
                        
                except socket.timeout:
                    continue
                except Exception as e:
                    if self._running:
                        print(f"BlenderWeave: Accept error: {e}")
                        time.sleep(1.0)
        except Exception as e:
            print(f"BlenderWeave: Server fatal error: {e}")
            self.state = "ERROR"
            set_ui_status("Server Error")
        finally:
            self._running = False

    def _handle_client(self, sock):
        """Read and execute commands from a single connected client."""
        while self._running:
            try:
                # Read 4-byte header for payload length
                header = self._recv_exact(sock, 4, timeout=30.0)
                if not header: break
                msg_len = struct.unpack('>I', header)[0]
                
                # Read payload
                data = self._recv_exact(sock, msg_len, timeout=30.0)
                if not data: break
                
                command = json.loads(data.decode('utf-8'))
                cmd_type = command.get("type", "unknown")
                print(f"BlenderWeave: Received command '{cmd_type}'")
                
                # Execute command in Blender's main thread
                completion_event = threading.Event()
                response_container = {"data": None}

                def execute_wrapper():
                    try:
                        # ALL bpy access happens here, safely in the main thread
                        res = self.execute_command(command)
                        response_container["data"] = res
                    except Exception as e:
                        print(f"BlenderWeave: Execution error: {e}")
                        response_container["data"] = {"status": "error", "message": str(e)}
                    finally:
                        completion_event.set()
                    return None

                bpy.app.timers.register(execute_wrapper, first_interval=0.0)
                
                if not completion_event.wait(timeout=60.0):
                    print(f"BlenderWeave: Command '{cmd_type}' execution timed out (60s)")
                    error_resp = {"status": "error", "message": "Command timed out in Blender main thread"}
                    self._send_framed(sock, json.dumps(error_resp).encode('utf-8'))
                    break
                
                # Send response back to client
                resp_bytes = json.dumps(response_container["data"]).encode('utf-8')
                self._send_framed(sock, resp_bytes)
                print(f"BlenderWeave: Sent response for '{cmd_type}'")

            except (ConnectionError, socket.error):
                print("BlenderWeave: Client disconnected or connection lost")
                break
            except Exception as e:
                print(f"BlenderWeave: Error in client loop: {e}")
                traceback.print_exc()
                break

    @staticmethod
    def _recv_exact(sock, n, timeout=None):
        """Read exactly n bytes from sock with optional total timeout."""
        buf = b''
        sock.settimeout(2.0)
        start_time = time.time()
        while len(buf) < n:
            try:
                chunk = sock.recv(n - len(buf))
                if not chunk:
                    return None
                buf += chunk
            except socket.timeout:
                if timeout and (time.time() - start_time) > timeout:
                    raise TimeoutError(f"Total receive timeout ({timeout}s) exceeded")
                continue
        return buf

    @staticmethod
    def _send_framed(sock, payload_bytes):
        """Send a length-prefixed frame."""
        header = struct.pack('>I', len(payload_bytes))
        sock.sendall(header + payload_bytes)

    def execute_command(self, command):
        try:
            return self._execute_command_internal(command)
        except Exception as e:
            print(f"Error executing command: {e}")
            traceback.print_exc()
            return {"status": "error", "message": str(e)}

    def _build_handlers(self):
        """Build the full handler dispatch dict."""
        handlers = {
            "get_scene_info": scene.get_scene_info,
            "get_object_info": scene.get_object_info,
            "get_viewport_screenshot": scene.get_viewport_screenshot,
            "execute_code": scene.execute_code,
            "get_polyhaven_status": polyhaven.get_polyhaven_status,
            "get_hyper3d_status": hyper3d.get_hyper3d_status,
            "get_sketchfab_status": sketchfab.get_sketchfab_status,
            "get_hunyuan3d_status": hunyuan3d.get_hunyuan3d_status,
            "get_trellis2_status": trellis2.get_trellis2_status,
            "build_node_graph": nodes.build_node_graph,
            "get_node_graph": nodes.get_node_graph,
            "list_node_types": nodes.list_node_types,
            "modify_object": modifiers.modify_object,
            "set_camera": camera.set_camera,
            "render_scene": camera.render_scene,
            "poll_render_job": camera.poll_render_job,
            "camera_walkthrough": camera.camera_walkthrough,
            "manage_collections": collections.manage_collections,
            "import_model": io_handler.import_model,
            "export_model": io_handler.export_model,
            "set_keyframe": scene.set_keyframe,
            "analyze_scene": scene.analyze_scene,
            "create_object": objects.create_object,
            "transform_object": objects.transform_object,
            "duplicate_object": objects.duplicate_object,
            "delete_object": objects.delete_object,
            "mesh_operation": mesh_ops.mesh_operation,
            "manage_materials": materials.manage_materials,
            "uv_operation": uv.uv_operation,
            "bake_textures": bake.bake_textures,
            "generate_lod_chain": lod.generate_lod_chain,
            "generate_collision_mesh": lod.generate_collision_mesh,
            "manage_armature": rigging.manage_armature,
            "manage_weights": rigging.manage_weights,
            "manage_shape_keys": rigging.manage_shape_keys,
            "manage_actions": animation.manage_actions,
            "manage_nla": animation.manage_nla,
            "manage_physics": physics.manage_physics,
            "manage_constraints": physics.manage_constraints,
            "set_viewport_shading": scene_tools.set_viewport_shading,
            "configure_render_settings": scene_tools.configure_render_settings,
            "volume_operation": volumes.volume_operation,
            "manage_selection": selection.manage_selection,
            "batch_transform": objects.batch_transform,
            "procedural_generate": procedural.procedural_generate,
            "get_scene_perception": perception.get_scene_perception,
            "get_viewport_thumbnail": perception.get_viewport_thumbnail,
            "get_scene_delta": perception.get_scene_delta,
            "manage_hierarchy": hierarchy.manage_hierarchy,
            "manage_drivers": drivers.manage_drivers,
            "manage_custom_properties": custom_props.manage_custom_properties,
            "manage_curves": curves.manage_curves,
            "manage_particles": particles.manage_particles,
            "save_file": file_ops.save_file,
            "open_file": file_ops.open_file,
            "undo": file_ops.undo,
            "redo": file_ops.redo,
            "set_frame": file_ops.set_frame,
            "set_viewport": viewport.set_viewport,
            "manage_lights": lights.manage_lights,
            "manage_world": world.manage_world,
            "manage_snapshots": snapshots.manage_snapshots,
            "render_region": render_region.render_region,
            "get_polyhaven_categories": polyhaven.get_polyhaven_categories,
            "search_polyhaven_assets": polyhaven.search_polyhaven_assets,
            "download_polyhaven_asset": polyhaven.download_polyhaven_asset,
            "set_texture": polyhaven.set_texture,
            "get_ambientcg_status": ambientcg.get_ambientcg_status,
            "search_ambientcg_assets": ambientcg.search_ambientcg_assets,
            "download_ambientcg_asset": ambientcg.download_ambientcg_asset,
            "get_polypizza_status": polypizza.get_polypizza_status,
            "search_polypizza_models": polypizza.search_polypizza_models,
            "download_polypizza_model": polypizza.download_polypizza_model,
            "get_smithsonian_status": smithsonian3d.get_smithsonian_status,
            "search_smithsonian_models": smithsonian3d.search_smithsonian_models,
            "download_smithsonian_model": smithsonian3d.download_smithsonian_model,
            "place_relative": objects.place_relative,
            "create_assembly": assembly.create_assembly,
        }

        if bpy.context.scene.blenderweave_use_hyper3d:
            handlers.update({
                "create_rodin_job": hyper3d.create_rodin_job,
                "poll_rodin_job_status": hyper3d.poll_rodin_job_status,
                "import_generated_asset": hyper3d.import_generated_asset,
            })

        if bpy.context.scene.blenderweave_use_hunyuan3d:
            handlers.update({
                "create_hunyuan_job": hunyuan3d.create_hunyuan_job,
                "poll_hunyuan_job_status": hunyuan3d.poll_hunyuan_job_status,
                "import_generated_asset_hunyuan": hunyuan3d.import_generated_asset_hunyuan,
            })

        if bpy.context.scene.blenderweave_use_trellis2:
            handlers.update({
                "create_trellis2_job": trellis2.create_trellis2_job,
                "poll_trellis2_job": trellis2.poll_trellis2_job,
            })

        if bpy.context.scene.blenderweave_use_sketchfab:
            handlers.update({
                "search_sketchfab_models": sketchfab.search_sketchfab_models,
                "get_sketchfab_model_preview": sketchfab.get_sketchfab_model_preview,
                "download_sketchfab_model": sketchfab.download_sketchfab_model,
            })

        return handlers

    def _execute_command_internal(self, command):
        cmd_type = command.get("type")
        params = command.get("params", {})

        if cmd_type == "ping":
            return {"status": "success", "result": {
                "pong": True,
                "blender_version": ".".join(str(v) for v in bpy.app.version),
            }}

        if cmd_type == "batch_execute":
            handlers = self._build_handlers()
            results = []
            bpy.ops.ed.undo_push(message="batch_execute start")
            for cmd in params.get("commands", []):
                tool = cmd.get("tool")
                h = handlers.get(tool)
                if not h:
                    results.append({"error": f"Unknown tool: {tool}"})
                    continue
                try:
                    results.append(h(**cmd.get("params", {})))
                except Exception as e:
                    results.append({"error": str(e)})
            bpy.ops.ed.undo_push(message="batch_execute end")
            result = {"results": results, "count": len(results)}
            return self._attach_perception_and_return(cmd_type, result)

        handlers = self._build_handlers()
        handler = handlers.get(cmd_type)
        if handler:
            result = handler(**params)
            return self._attach_perception_and_return(cmd_type, result)
        else:
            return {"status": "error", "message": f"Unknown command type: {cmd_type}"}

    READ_ONLY = {
        "get_scene_info", "get_object_info", "get_viewport_screenshot",
        "analyze_scene", "list_node_types", "get_node_graph",
        "get_polyhaven_status", "get_hyper3d_status",
        "get_sketchfab_status", "get_hunyuan3d_status",
        "get_trellis2_status",
        "get_scene_perception", "get_viewport_thumbnail",
        "get_scene_delta", "manage_snapshots", "undo_history",
        "poll_hunyuan_job_status", "poll_trellis2_job",
        "poll_rodin_job_status",
        "create_trellis2_job", "create_hunyuan_job", "create_rodin_job",
        "get_polyhaven_categories", "search_polyhaven_assets",
        "search_sketchfab_models", "get_sketchfab_model_preview",
        "get_ambientcg_status", "search_ambientcg_assets",
        "get_polypizza_status", "search_polypizza_models",
        "get_smithsonian_status", "search_smithsonian_models",
        "render_scene", "render_region",
        "save_file", "open_file", "undo", "redo", "set_frame",
        "configure_render_settings", "set_viewport_shading", "set_viewport",
        "manage_custom_properties", "manage_drivers",
    }

    def _attach_perception_and_return(self, cmd_type, result):
        if cmd_type not in self.READ_ONLY:
            try:
                ctx_scene = bpy.context.scene
                prev_perc = getattr(perception, '_last_perception', None)
                mode = getattr(ctx_scene, "blenderweave_perception_mode", "SMART")

                if mode == "COMPACT":
                    perc = perception.get_scene_perception(
                        include_spatial=False, include_lighting=False,
                        include_materials=False, include_constraints=True,
                        include_shadows=False, include_ray_grid=False,
                        include_multi_view=False, include_hierarchy=False,
                        include_physics=False, include_animation=False,
                        include_micro_render=False,
                    )
                elif mode == "SMART":
                    smart_radius = 8.0
                    try:
                        import mathutils
                        scene_min = mathutils.Vector((float('inf'),) * 3)
                        scene_max = mathutils.Vector((float('-inf'),) * 3)
                        found_mesh = False
                        for obj in bpy.context.scene.objects:
                            if obj.type == 'MESH' and obj.visible_get():
                                for corner in obj.bound_box:
                                    world_pt = obj.matrix_world @ mathutils.Vector(corner)
                                    scene_min = mathutils.Vector((min(scene_min[i], world_pt[i]) for i in range(3)))
                                    scene_max = mathutils.Vector((max(scene_max[i], world_pt[i]) for i in range(3)))
                                found_mesh = True
                        if found_mesh:
                            diag = (scene_max - scene_min).length
                            smart_radius = max(8.0, min(diag * 0.6, 100.0))
                    except Exception: pass
                    panel_radius = getattr(ctx_scene, "blenderweave_perception_radius", 15.0)
                    radius = panel_radius if panel_radius > 0 else smart_radius
                    perc = perception.get_scene_perception(
                        include_spatial=True, include_lighting=True,
                        include_materials=True, include_constraints=True,
                        include_shadows=True, include_ray_grid=True,
                        include_multi_view=True, include_hierarchy=True,
                        include_physics=False, include_animation=False,
                        include_micro_render=True, perception_radius=radius,
                    )
                else:
                    perc = perception.get_scene_perception(
                        include_spatial=getattr(ctx_scene, "blenderweave_fb_spatial", True),
                        include_lighting=getattr(ctx_scene, "blenderweave_fb_lighting", True),
                        include_materials=getattr(ctx_scene, "blenderweave_fb_materials", True),
                        include_constraints=getattr(ctx_scene, "blenderweave_fb_constraints", True),
                        include_shadows=getattr(ctx_scene, "blenderweave_fb_shadows", True),
                        include_ray_grid=getattr(ctx_scene, "blenderweave_fb_ray_grid", True),
                        include_multi_view=getattr(ctx_scene, "blenderweave_fb_multi_view", True),
                        include_hierarchy=getattr(ctx_scene, "blenderweave_fb_hierarchy", True),
                        include_physics=getattr(ctx_scene, "blenderweave_fb_physics", True),
                        include_animation=getattr(ctx_scene, "blenderweave_fb_animation", True),
                        include_micro_render=getattr(ctx_scene, "blenderweave_fb_micro_render", True),
                    )
                if isinstance(result, dict) and not perc.get("error"):
                    result["_auto_perception"] = perc
                    if prev_perc and not prev_perc.get("error"):
                        delta = _compute_auto_delta(prev_perc, perc)
                        if delta: result["_auto_delta"] = delta
            except Exception as fb_err:
                print(f"Auto-feedback failed: {fb_err}")
        return {"status": "success", "result": result}


def _compute_auto_delta(prev, curr):
    deltas = []
    prev_objs = {o["name"]: o for o in prev.get("visible_objects", []) if o.get("type") in ("MESH", None)}
    curr_objs = {o["name"]: o for o in curr.get("visible_objects", []) if o.get("type") in ("MESH", None)}

    for name in sorted(set(curr_objs) - set(prev_objs)): deltas.append(f"{name} added")
    for name in sorted(set(prev_objs) - set(curr_objs)): deltas.append(f"{name} removed")

    for name in sorted(set(prev_objs) & set(curr_objs)):
        po, co = prev_objs[name], curr_objs[name]
        changes = []
        p_wc, c_wc = po.get("world_center", [0,0,0]), co.get("world_center", [0,0,0])
        dist = sum((c_wc[i]-p_wc[i])**2 for i in range(3))**0.5
        if dist > 0.001: changes.append(f"moved {dist:.2f}m")
        p_cov, c_cov = po.get("screen_coverage_pct", 0), co.get("screen_coverage_pct", 0)
        if abs(p_cov - c_cov) > 1.0: changes.append(f"coverage {p_cov:.0f}%→{c_cov:.0f}%")
        p_mat = (po.get("material") or {}).get("name", "")
        c_mat = (co.get("material") or {}).get("name", "")
        if p_mat and c_mat and p_mat != c_mat: changes.append(f"material {p_mat}→{c_mat}")
        if changes: deltas.append(f"{name} {', '.join(changes)}")

    prev_lights = {l["name"]: l for l in prev.get("lights", [])}
    curr_lights = {l["name"]: l for l in curr.get("lights", [])}
    for name in sorted(set(curr_lights) - set(prev_lights)): deltas.append(f"light {name} added")
    for name in sorted(set(prev_lights) - set(curr_lights)): deltas.append(f"light {name} removed")
    for name in sorted(set(prev_lights) & set(curr_lights)):
        pl, cl = prev_lights[name], curr_lights[name]
        if abs(pl.get("energy", 0) - cl.get("energy", 0)) > 0.1: deltas.append(f"light {name} energy changed")

    return deltas
