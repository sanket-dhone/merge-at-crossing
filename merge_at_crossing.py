# SPDX-License-Identifier: GPL-2.0-or-later
"""Merge at Crossing - slide two vertices along their edges and merge them
where the edge lines cross.

Edit Mode: select two vertices, then Merge (M) > At Crossing, or right-click >
Merge at Crossing. Each vertex keeps the direction it comes from (the line
from its previous vertex) and slides along it until the two lines meet; both
are then merged there. Open corners are extended, overshooting ends are
trimmed back, and two ends of one straight line meet halfway.
"""

bl_info = {
    "name": "Merge at Crossing",
    "author": "Sanket Dhone",
    "version": (1, 0, 0),
    "blender": (4, 2, 0),
    "location": "View3D > Edit Mode > Merge (M) > At Crossing, or right-click menu",
    "description": "Slide two vertices along their edges to where the edge "
                   "lines cross and merge them there",
    "category": "Mesh",
}

import bmesh
import bpy
from bpy.props import BoolProperty
from bpy.types import Operator
from mathutils.geometry import intersect_line_line

# edges closer to parallel than this (sine of the angle, ~0.0006 degrees)
# never cross; only collinear ones can still meet
_PARALLEL_SIN = 1e-5
# parallel edges count as collinear when their offset is below this share of
# the gap between the two vertices
_COLLINEAR_TOL = 1e-4
# skew lines that miss each other by less than this (world units) are
# reported as a clean crossing
_MISS_REPORT = 1e-6


class CrossingError(Exception):
    pass


def _selected_pair(context):
    """The two selected vertices, in selection order when it is known."""
    picked = []
    for obj in context.objects_in_mode_unique_data:
        if obj.type != 'MESH':
            continue
        bm = bmesh.from_edit_mesh(obj.data)
        verts = [v for v in bm.verts if v.select]
        if verts:
            picked.append((obj, bm, verts))
    total = sum(len(verts) for _, _, verts in picked)
    if total != 2:
        raise CrossingError(f"Select exactly 2 vertices ({total} selected)")
    if len(picked) != 1:
        raise CrossingError("Both vertices must be in the same object")
    obj, bm, verts = picked[0]
    history = [e for e in bm.select_history if isinstance(e, bmesh.types.BMVert)]
    if len(history) == 2 and set(history) == set(verts):
        verts = history
    return obj, bm, verts[0], verts[1]


def _previous_vertex(vert, other):
    """The neighbour `vert` continues from: of its edges, the one whose
    extension through `vert` heads most toward `other`. An edge joining the
    two selected vertices is ignored, so a chamfer edge can be collapsed."""
    to_other = other.co - vert.co
    if to_other.length_squared:
        to_other.normalize()
    best, best_dot = None, -2.0
    for edge in vert.link_edges:
        neighbour = edge.other_vert(vert)
        if neighbour is other:
            continue
        direction = vert.co - neighbour.co
        if not direction.length_squared:
            continue
        dot = direction.normalized().dot(to_other)
        if dot > best_dot:
            best, best_dot = neighbour, dot
    if best is None:
        raise CrossingError(f"Vertex {vert.index} has no edge to slide along")
    return best


def _crossing(a0, a1, b0, b1):
    """Where line a0->a1 meets line b0->b1 (halfway between the closest
    points when the lines are skew), and the gap vector between the lines
    there."""
    da = a1 - a0
    db = b1 - b0
    if da.cross(db).length <= _PARALLEL_SIN * da.length * db.length:
        axis = da.normalized()
        span = b1 - a1
        offset = span - axis * span.dot(axis)
        if offset.length > max(_COLLINEAR_TOL * span.length, 1e-9):
            raise CrossingError("The two edges are parallel and never cross")
        # both ends lie on one line: meet halfway
        return (a1 + b1) / 2, offset
    pa, pb = intersect_line_line(a0, a1, b0, b1)
    return (pa + pb) / 2, pa - pb


def _format_length(context, value):
    units = context.scene.unit_settings
    if units.system == 'NONE':
        return f"{value:.6g}"
    return bpy.utils.units.to_string(units.system, 'LENGTH',
                                     value * units.scale_length, precision=4)


class MAC_OT_merge_at_crossing(Operator):
    bl_idname = "mesh.merge_at_crossing"
    bl_label = "Merge at Crossing"
    bl_description = ("Slide the two selected vertices along their edges until "
                      "the edge lines cross, then merge them there")
    bl_options = {'REGISTER', 'UNDO'}

    merge: BoolProperty(
        name="Merge",
        description="Weld the two vertices into one at the crossing. Off "
                    "moves both onto the crossing but keeps them separate",
        default=True,
    )
    allow_trim: BoolProperty(
        name="Allow Trim",
        description="Let a vertex slide back along its own edge when the "
                    "lines cross behind it (ends that overshoot each other)",
        default=True,
    )

    @classmethod
    def poll(cls, context):
        return context.mode == 'EDIT_MESH'

    def execute(self, context):
        try:
            return self._run(context)
        except CrossingError as exc:
            self.report({'WARNING'}, str(exc))
            return {'CANCELLED'}

    def _run(self, context):
        obj, bm, v1, v2 = _selected_pair(context)
        n1 = _previous_vertex(v1, v2)
        n2 = _previous_vertex(v2, v1)
        point, miss = _crossing(n1.co, v1.co, n2.co, v2.co)

        to_world = obj.matrix_world.to_3x3()
        slides = []
        for vert, prev in ((v1, n1), (v2, n2)):
            edge = vert.co - prev.co
            travel = (point - vert.co).dot(edge.normalized())
            if travel < 0.0:
                if not self.allow_trim:
                    raise CrossingError(
                        f"The lines cross behind vertex {vert.index}; enable "
                        "Allow Trim to slide it back")
                if -travel >= edge.length * (1.0 - 1e-6):
                    raise CrossingError(
                        f"The crossing lies past the previous vertex of vertex "
                        f"{vert.index}; sliding there would fold its edge")
            slides.append(travel * (to_world @ edge.normalized()).length)

        if self.merge:
            bmesh.ops.pointmerge(bm, verts=[v1, v2], merge_co=point)
            kept = v2 if v2.is_valid else v1
            kept.select_set(True)
            bm.select_history.clear()
            bm.select_history.add(kept)
        else:
            v1.co = point
            v2.co = point
        bm.select_flush_mode()
        bmesh.update_edit_mesh(obj.data, loop_triangles=True,
                               destructive=self.merge)

        moved = ", ".join(
            ("extended " if s >= 0.0 else "trimmed ")
            + _format_length(context, abs(s)) for s in slides)
        message = ("Merged at crossing" if self.merge else "Moved to crossing") \
            + f" ({moved})"
        world_miss = (to_world @ miss).length
        if world_miss > _MISS_REPORT:
            message += f"; lines pass {_format_length(context, world_miss)} apart"
        self.report({'INFO'}, message)
        return {'FINISHED'}


def draw_merge_menu(self, context):
    self.layout.operator(MAC_OT_merge_at_crossing.bl_idname, text="At Crossing")


def draw_vertex_menu(self, context):
    self.layout.separator()
    self.layout.operator(MAC_OT_merge_at_crossing.bl_idname)


def draw_context_menu(self, context):
    if not context.tool_settings.mesh_select_mode[0]:
        return
    self.layout.separator()
    self.layout.operator(MAC_OT_merge_at_crossing.bl_idname)


_MENUS = (
    ("VIEW3D_MT_edit_mesh_merge", draw_merge_menu),
    ("VIEW3D_MT_edit_mesh_vertices", draw_vertex_menu),
    ("VIEW3D_MT_edit_mesh_context_menu", draw_context_menu),
)


def register():
    bpy.utils.register_class(MAC_OT_merge_at_crossing)
    for menu, draw in _MENUS:
        getattr(bpy.types, menu).append(draw)


def unregister():
    for menu, draw in reversed(_MENUS):
        getattr(bpy.types, menu).remove(draw)
    bpy.utils.unregister_class(MAC_OT_merge_at_crossing)


if __name__ == "__main__":
    register()
