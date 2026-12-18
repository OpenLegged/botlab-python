"""Semantic / thermal camera labels and the model names they resolve.

Ports the TypeScript suites ``cameraObservationConfig.test.ts`` (label
fields), ``cameraObservationLabels.test.ts`` (the lookup table and its
errors) and ``cameraObservationObjects.test.ts`` (name and body-tree
resolution) against real MuJoCo models and hand-built name tables.
"""

import math
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from botlab._runtime._observations import _camera_config as camera_config
from botlab._runtime._observations import _camera_labels as labels

# Bodies: 0 world, 1 robot, 2 pelvis (child of robot), 3 head (child of pelvis), 4 ball.
# MuJoCo numbers geoms by body, in document order: 0 floor, 1 unnamed crate (world),
# 2 torso, 3 unnamed sphere (pelvis), 4 head_geom, 5 ball.
TREE_XML = """
<mujoco>
  <worldbody>
    <geom name="floor" type="plane" size="5 5 0.1"/>
    <geom type="box" size="0.1 0.1 0.1" pos="2 2 0.1"/>
    <body name="robot" pos="0 0 0.5">
      <body name="pelvis">
        <geom name="torso" type="box" size="0.1 0.1 0.1"/>
        <geom type="sphere" size="0.05" pos="0 0 0.2"/>
        <body name="head" pos="0 0 0.3">
          <geom name="head_geom" type="box" size="0.05 0.05 0.05"/>
        </body>
      </body>
    </body>
    <body name="ball" pos="1 0 0.3">
      <geom name="ball" type="sphere" size="0.3"/>
    </body>
  </worldbody>
</mujoco>
"""


@pytest.fixture(scope="module")
def tree():
    return mujoco.MjModel.from_xml_string(TREE_XML)


def semantic(*classes):
    return camera_config.read_camera_config(
        {"outputMode": "semantic", "semanticClasses": list(classes)}
    )


def thermal(*sources, background=-8, ambient=21.5):
    return camera_config.read_camera_config({
        "outputMode": "thermal",
        "thermalBackground": background,
        "thermalAmbient": ambient,
        "thermalSources": list(sources),
    })


# ---------------------------------------------------------------------------
# preset fields (cameraObservationLabelConfig.ts)
# ---------------------------------------------------------------------------


def test_semantic_preset_reads_classes_with_their_selectors():
    config = camera_config.read_camera_config({
        "outputMode": "semantic",
        "semanticClasses": [{"id": 3, "name": " robot ", "geoms": ["torso"], "bodies": ["head"]}],
    })
    assert config["semanticClasses"] == [
        {"id": 3, "name": "robot", "geoms": ["torso"], "bodies": ["head"], "bodyTrees": []}
    ]
    assert config["thermal"] is None
    assert config["thermalDisplay"] is None


def test_thermal_preset_and_its_optional_display_range():
    config = thermal({"temperature": 40, "geoms": ["radiator"]})
    assert config["thermal"] == {
        "background": -8.0,
        "ambient": 21.5,
        "sources": [{"temperature": 40.0, "geoms": ["radiator"], "bodies": [], "bodyTrees": []}],
    }
    assert config["semanticClasses"] == []
    assert config["thermalDisplay"] is None

    displayed = camera_config.read_camera_config({
        "outputMode": "thermal",
        "thermalBackground": -5,
        "thermalAmbient": 20,
        "thermalSources": [{"temperature": 40, "geoms": ["radiator"]}],
        "thermalDisplay": {"min": 12.5, "max": 48},
    })
    assert displayed["thermalDisplay"] == {"min": 12.5, "max": 48.0}
    # An explicit empty list says "no sources": every geom then reads the ambient.
    assert thermal()["thermal"]["sources"] == []


@pytest.mark.parametrize(
    "source, message",
    [
        ({"outputMode": "semantic"}, "outputMode semantic requires semanticClasses"),
        ({"outputMode": "semantic", "semanticClasses": None}, "outputMode semantic requires semanticClasses"),
        ({"outputMode": "semantic", "semanticClasses": []}, "semanticClasses must be a non-empty list"),
        ({"outputMode": "thermal"}, "outputMode thermal requires thermalBackground"),
        (
            {"outputMode": "thermal", "thermalBackground": 1, "thermalAmbient": 2},
            "outputMode thermal requires thermalSources",
        ),
        (
            {
                "outputMode": "semantic",
                "semanticClasses": [{"id": 1, "name": "a", "geoms": ["x"]}, {"id": 1, "name": "b", "geoms": ["y"]}],
            },
            "semanticClasses declares id 1 twice",
        ),
        (
            {
                "outputMode": "semantic",
                "semanticClasses": [{"id": 1, "name": "a", "geoms": ["x"]}, {"id": 2, "name": "a", "geoms": ["y"]}],
            },
            'semanticClasses declares name "a" twice',
        ),
        (
            {"outputMode": "semantic", "semanticClasses": [{"id": 1, "name": "a"}]},
            "semanticClasses[0] must list geoms, bodies or bodyTrees",
        ),
        (
            {"outputMode": "semantic", "semanticClasses": [{"id": 1, "name": "a", "bodies": [], "bodyTrees": ""}]},
            "semanticClasses[0] must list geoms, bodies or bodyTrees",
        ),
        ({"outputMode": "semantic", "semanticClasses": ["a"]}, "semanticClasses[0] must be a mapping"),
        (
            {"outputMode": "semantic", "semanticClasses": [{"id": 1, "name": "a", "geom": ["torso"]}]},
            'semanticClasses[0] has unknown keys ["geom"]',
        ),
        (
            {"outputMode": "semantic", "semanticClasses": [{"id": 1, "name": "a", "bodyTrees": [1]}]},
            "semanticClasses[0].bodyTrees must be a list of names",
        ),
        (
            {
                "outputMode": "thermal",
                "thermalBackground": 1,
                "thermalAmbient": 2,
                "thermalSources": [{"temperature": 40}],
            },
            "thermalSources[0] must list geoms, bodies or bodyTrees",
        ),
        (
            {
                "outputMode": "thermal",
                "thermalBackground": 1,
                "thermalAmbient": 2,
                "thermalSources": [{"temperature": 40, "bodies": ["head"], "temp": 1}],
            },
            'thermalSources[0] has unknown keys ["temp"]',
        ),
        (
            {
                "outputMode": "thermal",
                "thermalBackground": 1,
                "thermalAmbient": 2,
                "thermalSources": {},
            },
            "thermalSources must be a list",
        ),
        (
            {
                "outputMode": "thermal",
                "thermalBackground": -5,
                "thermalAmbient": 20,
                "thermalSources": [],
                "thermalDisplay": {"min": 30, "max": 20},
            },
            "thermalDisplay.min must be less than thermalDisplay.max",
        ),
        (
            {
                "outputMode": "thermal",
                "thermalBackground": -5,
                "thermalAmbient": 20,
                "thermalSources": [],
                "thermalDisplay": {"min": 20, "max": 20},
            },
            "thermalDisplay.min must be less than thermalDisplay.max",
        ),
        (
            {
                "outputMode": "thermal",
                "thermalBackground": -5,
                "thermalAmbient": 20,
                "thermalSources": [],
                "thermalDisplay": {"min": 0},
            },
            "thermalDisplay.max must be a finite number",
        ),
        (
            {
                "outputMode": "thermal",
                "thermalBackground": -5,
                "thermalAmbient": 20,
                "thermalSources": [],
                "thermalDisplay": {"min": 0, "max": 10, "span": 1},
            },
            'thermalDisplay has unknown keys ["span"]',
        ),
        (
            {
                "outputMode": "thermal",
                "thermalBackground": -5,
                "thermalAmbient": 20,
                "thermalSources": [],
                "thermalDisplay": 10,
            },
            "thermalDisplay must be a mapping",
        ),
    ],
)
def test_label_field_errors(source, message):
    with pytest.raises(ValueError) as ctx:
        camera_config.read_camera_config(dict(source, target="torso"))
    assert message in str(ctx.value)


@pytest.mark.parametrize("class_id", [0, -1, 256, 1.5, "3", True, None])
def test_class_id_is_an_integer_from_1_to_255(class_id):
    with pytest.raises(ValueError) as ctx:
        semantic({"id": class_id, "name": "robot", "geoms": ["a"]})
    assert "semanticClasses[0].id must be an integer between 1 and 255" in str(ctx.value)
    assert semantic({"id": 255, "name": "robot", "geoms": ["a"]})["semanticClasses"][0]["id"] == 255


@pytest.mark.parametrize("name", ["", "  ", 3, None])
def test_class_name_is_a_non_empty_string(name):
    with pytest.raises(ValueError) as ctx:
        semantic({"id": 1, "name": name, "geoms": ["a"]})
    assert "semanticClasses[0].name must be a non-empty string" in str(ctx.value)


@pytest.mark.parametrize("temperature", [math.nan, math.inf, "40", None, True])
def test_temperature_is_a_finite_number(temperature):
    with pytest.raises(ValueError) as ctx:
        thermal({"temperature": temperature, "geoms": ["ball"]})
    assert "thermalSources[0].temperature must be a finite number" in str(ctx.value)


@pytest.mark.parametrize("field", ["thermalBackground", "thermalAmbient"])
def test_background_and_ambient_are_numbers(field):
    with pytest.raises(ValueError) as ctx:
        camera_config.read_camera_config({
            "target": "torso", "outputMode": "thermal",
            "thermalBackground": -5, "thermalAmbient": 20, "thermalSources": [],
            field: "20",
        })
    assert f"{field} must be a finite number" in str(ctx.value)


@pytest.mark.parametrize("output_mode", ["rgb", "depth", "rgbd"])
@pytest.mark.parametrize(
    "field, value",
    [
        ("semanticClasses", [{"id": 1, "name": "robot", "bodyTrees": ["pelvis"]}]),
        ("thermalBackground", 1),
        ("thermalAmbient", 1),
        ("thermalSources", []),
        ("thermalDisplay", {"min": 0, "max": 1}),
    ],
)
def test_label_fields_belong_to_their_mode(output_mode, field, value):
    with pytest.raises(ValueError) as ctx:
        camera_config.read_camera_config({"target": "torso", "outputMode": output_mode, field: value})
    assert f"{field} requires outputMode {'semantic' if field == 'semanticClasses' else 'thermal'}" in str(
        ctx.value
    )


def test_an_empty_yaml_key_is_not_a_value_and_the_modes_stay_apart():
    config = camera_config.read_camera_config({
        "target": "torso", "outputMode": "rgb", "semanticClasses": None, "thermalDisplay": None,
    })
    assert (config["semanticClasses"], config["thermal"], config["thermalDisplay"]) == ([], None, None)
    with pytest.raises(ValueError, match="thermalBackground requires outputMode thermal"):
        camera_config.read_camera_config({
            "outputMode": "semantic",
            "semanticClasses": [{"id": 1, "name": "robot", "bodyTrees": ["pelvis"]}],
            "thermalBackground": 1,
        })
    with pytest.raises(ValueError, match="semanticClasses requires outputMode semantic"):
        camera_config.read_camera_config({
            "target": "torso", "outputMode": "thermal", "thermalBackground": -5, "thermalAmbient": 20,
            "thermalSources": [], "semanticClasses": [{"id": 1, "name": "robot", "bodyTrees": ["pelvis"]}],
        })


def test_thermal_display_range_spans_the_declared_temperatures():
    declared = thermal({"temperature": 40, "geoms": ["ball"]})
    assert labels.camera_thermal_display_range(declared) == (-8.0, 40.0)
    displayed = camera_config.read_camera_config({
        "outputMode": "thermal", "thermalBackground": -5, "thermalAmbient": 20,
        "thermalSources": [{"temperature": 40, "geoms": ["ball"]}],
        "thermalDisplay": {"min": 12.5, "max": 48},
    })
    assert labels.camera_thermal_display_range(displayed) == (12.5, 48.0)
    # One temperature everywhere still needs a ramp to draw.
    uniform = camera_config.read_camera_config({
        "outputMode": "thermal", "thermalBackground": 21, "thermalAmbient": 21, "thermalSources": [],
    })
    assert labels.camera_thermal_display_range(uniform) == (21.0, 22.0)
    with pytest.raises(ValueError, match="only a thermal camera has a display range"):
        labels.camera_thermal_display_range(camera_config.read_camera_config({"target": "t", "outputMode": "depth"}))


# ---------------------------------------------------------------------------
# the lookup table (cameraObservationLabels.ts)
# ---------------------------------------------------------------------------


def test_table_layout_is_nothing_then_geoms_then_body_owned_visuals(tree):
    assert (labels.camera_label_table_length(tree), labels.camera_label_body_offset(tree)) == (12, 7)


def test_table_labels_every_geom_of_a_body_tree(tree):
    table = labels.camera_label_table(tree, semantic(
        {"id": 7, "name": "robot", "bodyTrees": ["robot"]},
        {"id": 2, "name": "ball", "geoms": ["ball"]},
    ))
    assert table.tolist() == [
        0,                      # nothing hit
        0, 0, 7, 7, 7, 2,       # floor, crate, torso, sphere, head_geom, ball
        0, 7, 7, 7, 0,          # visuals owned by world, robot, pelvis, head, ball
    ]


def test_table_reaches_unnamed_geoms_only_through_their_body(tree):
    by_name = labels.camera_label_table(tree, semantic(
        {"id": 1, "name": "named", "geoms": ["floor", "torso", "head_geom", "ball"]}
    ))
    # The unnamed sphere (pelvis) and the unnamed crate (world) stay class 0.
    assert by_name.tolist() == [0, 1, 0, 1, 0, 1, 1, 0, 0, 0, 0, 0]
    by_body = labels.camera_label_table(tree, thermal(
        {"temperature": 5, "bodies": ["pelvis", "world"]}, background=-8, ambient=21.5,
    ))
    # pelvis (torso, sphere) and world (floor, crate) at 5 degrees; the rest ambient.
    assert by_body.tolist() == [
        -8,
        5, 5, 5, 5, 21.5, 21.5,
        5, 21.5, 5, 21.5, 21.5,
    ]


def test_table_matches_bodies_and_single_geoms_without_spreading_to_children(tree):
    table = labels.camera_label_table(tree, semantic(
        {"id": 4, "name": "pelvis", "bodies": ["pelvis"]},
        {"id": 5, "name": "head", "geoms": ["head_geom"]},
    ))
    assert table.tolist() == [0, 0, 0, 4, 4, 5, 0, 0, 0, 4, 0, 0]


def test_table_gives_a_thermal_camera_background_ambient_and_source_temperatures(tree):
    table = labels.camera_label_table(tree, thermal(
        {"temperature": 42, "geoms": ["torso"]},
        {"temperature": 90, "bodies": ["head"]},
    ))
    assert table.tolist() == [
        -8,
        21.5, 21.5, 42, 21.5, 90, 21.5,
        21.5, 21.5, 21.5, 90, 21.5,
    ]
    assert table.dtype == np.float32


def test_table_against_a_compiled_model_with_a_welded_robot():
    # The MuJoCo WASM case of cameraObservationLabels.test.ts.
    model = mujoco.MjModel.from_xml_string("""
      <mujoco model="camera-labels">
        <worldbody>
          <geom name="floor" type="plane" size="5 5 0.1"/>
          <body name="robot" pos="0 0 0.5">
            <freejoint/>
            <geom name="torso" type="box" size="0.1 0.1 0.1"/>
            <geom type="sphere" size="0.05" pos="0 0 0.2"/>
            <body name="head" pos="0 0 0.3">
              <geom name="head_geom" type="box" size="0.05 0.05 0.05"/>
            </body>
          </body>
          <geom name="ball" type="sphere" pos="1 0 0.3" size="0.3"/>
        </worldbody>
      </mujoco>
    """)
    assert (model.ngeom, model.nbody) == (5, 3)
    table = labels.camera_label_table(model, thermal(
        {"temperature": 36.5, "bodyTrees": ["robot"]},
        {"temperature": 80, "geoms": ["ball"]},
    ))
    assert table.tolist() == [
        -8,                      # nothing hit
        21.5, 80, 36.5, 36.5, 36.5,   # floor, ball, torso, unnamed sphere, head_geom
        21.5, 36.5, 36.5,        # visuals owned by world, robot, head
    ]


def test_two_selectors_of_one_entry_may_overlap_but_not_two_entries(tree):
    labels.camera_label_table(tree, semantic({"id": 1, "name": "robot", "geoms": ["torso"], "bodies": ["pelvis"]}))
    with pytest.raises(ValueError) as ctx:
        labels.camera_label_table(tree, semantic(
            {"id": 1, "name": "robot", "bodyTrees": ["robot"]},
            {"id": 2, "name": "head", "geoms": ["head_geom"]},
        ))
    assert str(ctx.value) == (
        '[CameraObservation] semanticClasses[0] ("robot") and semanticClasses[1] ("head") '
        'both claim geom #4 "head_geom"'
    )
    with pytest.raises(ValueError) as ctx:
        labels.camera_label_table(tree, thermal(
            {"temperature": 1, "bodies": ["head"]},
            {"temperature": 2, "bodyTrees": ["robot"]},
        ))
    assert str(ctx.value) == (
        "[CameraObservation] thermalSources[0] (1 °C) and thermalSources[1] (2 °C) "
        'both claim body #3 "head"'
    )


@pytest.mark.parametrize(
    "config, message",
    [
        (semantic({"id": 1, "name": "ghost", "geoms": ["nope"]}), 'geom "nope" not found in the model'),
        (thermal({"temperature": 1, "bodyTrees": ["nope"]}), 'body "nope" not found in the model'),
    ],
)
def test_table_fails_on_a_name_the_model_does_not_have(tree, config, message):
    with pytest.raises(ValueError, match=message):
        labels.camera_label_table(tree, config)


def test_table_lists_every_missing_name(tree):
    with pytest.raises(ValueError) as ctx:
        labels.camera_label_table(tree, semantic({"id": 1, "name": "ghost", "geoms": ["b", "a", "torso", "a"]}))
    assert 'geom "b", "a" not found in the model' in str(ctx.value)


def test_table_is_only_defined_for_semantic_and_thermal_cameras(tree):
    with pytest.raises(ValueError, match="only a semantic or thermal camera has a label table"):
        labels.camera_label_table(tree, camera_config.read_camera_config({"target": "t", "outputMode": "depth"}))


# ---------------------------------------------------------------------------
# names, body trees and exclusions (cameraObservationObjects.ts)
# ---------------------------------------------------------------------------


def test_element_labels_name_the_unnamed_by_index(tree):
    assert labels.camera_mujoco_element_label(tree, "geom", 0) == 'geom #0 "floor"'
    assert labels.camera_mujoco_element_label(tree, "geom", 1) == "geom #1"
    assert labels.camera_mujoco_element_label(tree, "body", 1) == 'body #1 "robot"'
    # MuJoCo points an unnamed element at an empty entry: no name selects it.
    assert labels.resolve_camera_names(tree, ["floor"], "geom") == {0}
    with pytest.raises(ValueError, match='geom "crate" not found in the model'):
        labels.resolve_camera_names(tree, ["crate"], "geom")


def test_exclusions_resolve_to_ids(tree):
    exclusions = labels.resolve_camera_exclusions(tree, ["head_geom"], ["ball"], [])
    assert (exclusions["geom_ids"], exclusions["body_ids"]) == ({4}, {4})
    assert labels.resolve_camera_exclusions(tree, [], [], []) == {"geom_ids": set(), "body_ids": set()}


@pytest.mark.parametrize(
    "geoms, bodies, trees, message",
    [
        (["head_link"], [], [], 'geom "head_link" not found in the model'),
        ([], ["torso"], [], 'body "torso" not found in the model'),
        ([], [], ["robot", "ghost"], 'body "ghost" not found in the model'),
    ],
)
def test_exclusions_fail_on_unknown_names(tree, geoms, bodies, trees, message):
    with pytest.raises(ValueError, match=message):
        labels.resolve_camera_exclusions(tree, geoms, bodies, trees)


def test_a_body_tree_covers_every_descendant_while_a_body_stays_alone(tree):
    whole_robot = labels.resolve_camera_exclusions(tree, [], [], ["robot"])
    assert whole_robot["body_ids"] == {1, 2, 3}
    assert whole_robot["geom_ids"] == set()
    # Excluding a body by name does not take its children with it.
    assert labels.resolve_camera_exclusions(tree, [], ["pelvis"], [])["body_ids"] == {2}
    # A tree root named like one of its descendants still covers the whole subtree.
    assert labels.resolve_camera_exclusions(tree, [], ["robot"], ["head"])["body_ids"] == {1, 3}


def test_body_trees_walk_without_assuming_parents_come_first():
    # A hand-built name table in which body 1 (hand) is a child of body 2 (arm).
    model = SimpleNamespace(body_parentid=np.array([0, 2, 0]))
    assert labels.camera_body_tree_ids(model, [2]) == [2, 1]
    assert labels.camera_body_tree_ids(model, []) == []


# ---------------------------------------------------------------------------
# JavaScript value rendering in messages
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "value, text",
    [
        (75, "75"),
        (75.0, "75"),
        (36.5, "36.5"),
        (-0.0, "-0"),
        (0.1 + 0.2, "0.30000000000000004"),
        (1e21, "1e+21"),
        (1e20, "100000000000000000000"),
        (1e-7, "1e-7"),
        (1.5e-6, "0.0000015"),
        (math.nan, "NaN"),
        (math.inf, "Infinity"),
        (-math.inf, "-Infinity"),
        (True, "true"),
        (1.2345678901234568e20, "123456789012345680000"),
        (123456789012345680000.0, "123456789012345680000"),
    ],
)
def test_js_number_matches_ecmascript_to_string(value, text):
    assert labels.js_number(value) == text


def test_js_strings_and_arrays_read_like_the_browser():
    assert labels.js_string_array(["a", "b"]) == '["a","b"]'
    assert labels.js_string_array(['say "hi"']) == '["say \\"hi\\""]'
    assert labels.js_shown_value("x") == '"x"'
    assert labels.js_shown_value(None) == "null"
    assert labels.js_shown_value(labels.UNDEFINED) == "undefined"
    assert labels.js_shown({"a": 1}, "b") == "undefined"
