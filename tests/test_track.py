import pytest
import numpy as np
import tempfile
import os
import csv
from racing.track import Track, compute_normals, get_segment_lengths, get_cumulative_distance


def test_oval_generation():
    track = Track.generate_oval(100.0, 50.0, 10.0, 200)
    assert track.centerline.shape[1] == 2
    assert track.centerline.shape[0] == 200


def test_oval_normals_are_unit_vectors():
    track = Track.generate_oval(100.0, 50.0, 10.0, 200)
    magnitudes = np.linalg.norm(track.normals, axis=1)
    np.testing.assert_allclose(magnitudes, 1.0, atol=1e-6)


def test_normals_perpendicular_to_tangent():
    track = Track.generate_oval(100.0, 50.0, 10.0, 200)
    points = track.centerline
    diffs = np.roll(points, -1, axis=0) - points
    tangents = diffs / np.linalg.norm(diffs, axis=1)[:, np.newaxis]
    dots = np.sum(track.normals * tangents, axis=1)
    np.testing.assert_allclose(dots, 0.0, atol=0.1)


def test_racing_line_center():
    track = Track.generate_oval(100.0, 50.0, 10.0, 200)
    rl = track.get_racing_line(np.zeros(200))
    np.testing.assert_allclose(rl, track.centerline, atol=1e-5)


def test_racing_line_boundaries():
    track = Track.generate_oval(100.0, 50.0, 10.0, 200)
    rl_left = track.get_racing_line(np.ones(200))
    left_boundary = track.get_boundary('left')
    np.testing.assert_allclose(rl_left, left_boundary, atol=1e-5)


def test_segment_lengths_positive():
    track = Track.generate_oval(100.0, 50.0, 10.0, 200)
    lengths = get_segment_lengths(track.centerline)
    assert np.all(lengths > 0)


def test_cumulative_distance_monotonic():
    track = Track.generate_oval(100.0, 50.0, 10.0, 200)
    cum_dist = get_cumulative_distance(track.centerline)
    diffs = np.diff(cum_dist)
    assert np.all(diffs >= 0)


def test_total_length_reasonable():
    straight = 100.0
    radius = 50.0
    track = Track.generate_oval(straight, radius, 10.0, 200)
    expected_length = 2 * straight + 2 * np.pi * radius
    assert abs(track.total_length - expected_length) / expected_length < 0.1


def test_figure_eight_generation():
    track = Track.generate_figure_eight(100.0, 10.0, 400)
    assert track.centerline.shape == (400, 2)
    assert track.get_boundary('left').shape == (400, 2)
    assert track.get_boundary('right').shape == (400, 2)


def test_generators_kart_and_suzuka():
    kart = Track.generate_kart_track()
    assert kart.centerline.shape[0] > 100
    assert kart.total_length > 500

    suzuka = Track.generate_suzuka_s()
    assert suzuka.centerline.shape[0] > 100
    assert suzuka.total_length > 1500


def test_tumftm_csv_schema_parsing():
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "tum_track.csv")
        with open(path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['# x_m', 'y_m', 'w_tr_right_m', 'w_tr_left_m'])
            theta = np.linspace(0, 2*np.pi, 50, endpoint=False)
            for t in theta:
                writer.writerow([100 * np.cos(t), 100 * np.sin(t), 6.0, 6.0])

        loaded = Track.from_csv(path)
        assert loaded.centerline.shape[0] == 300
        assert np.all(loaded.widths > 3.0)
