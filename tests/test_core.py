import io
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import torch
from trisage import SpectralPartition, TriSAGEEmbedding, patch_evidence, safety_regularization
from trisage.evidence import response_evidence
from trisage.models import CTRModel


class CoreTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(22)
        torch.set_num_threads(1)
        self.gen = torch.randn(24, 12)
        self.intent = self.gen + torch.randn(24, 12) * 0.2
        self.evidence = torch.randn(24, 9)

    def embedding(self, **kwargs):
        return TriSAGEEmbedding(self.gen, self.intent, self.evidence, embedding_dim=8,
                                protected_dim=3, null_dim=3, adapter_hidden=12, dropout=0, **kwargs)

    def test_centered_covariance_partition_and_shared_origin(self):
        partition = SpectralPartition(self.gen, 3, 3)
        centered = self.gen - self.gen.mean(0)
        reconstructed = partition.basis @ torch.diag(partition.spectrum) @ partition.basis.T
        torch.testing.assert_close(reconstructed, centered.T @ centered / 23, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(partition.basis.T @ partition.basis, torch.eye(12), atol=1e-5, rtol=1e-5)
        self.assertEqual(partition.editable_basis.shape, (12, 6))
        torch.testing.assert_close(partition.editable(self.gen).mean(0), torch.zeros(6), atol=1e-6, rtol=0)
        torch.testing.assert_close(partition.editable(self.intent) - partition.editable(self.gen),
                                   (self.intent - self.gen) @ partition.editable_basis, atol=1e-6, rtol=1e-5)

    def test_spectral_prior_matches_clipped_inverse_spectrum(self):
        partition = SpectralPartition(self.gen, 3, 3, gamma=1, scale_max=2)
        torch.testing.assert_close(partition.spectral_scale, (partition.spectrum[3:9] + 1e-8).reciprocal().clamp(0, 2))

    def test_protected_and_null_perturbations_cannot_enter_editable_residual(self):
        embedding = self.embedding()
        excluded = embedding.spectral.basis[:, 0] + embedding.spectral.basis[:, -1]
        original = embedding.spectral.editable(self.intent) - embedding.spectral.editable(self.gen)
        changed = embedding.spectral.editable(self.intent + excluded) - embedding.spectral.editable(self.gen)
        torch.testing.assert_close(original, changed, atol=1e-6, rtol=1e-5)

    def test_visual_descriptor_preserves_signed_view_difference(self):
        gen, intent = torch.tensor([[1.0, 0.0]]), torch.tensor([[-1.0, 0.0]])
        result = response_evidence(gen, intent, topk=1)
        self.assertEqual(tuple(result.shape), (1, 9))
        torch.testing.assert_close(result[0, [0, 1, 3, 4, 6, 7, 8]], torch.tensor([0.5, 0.5, -0.5, 0.0, -1.0, 0.0, 0.0]))
        self.assertGreater(float(result[0, 2]), 0)

    def test_patch_matching_is_cosine_and_uses_distinct_clip_space(self):
        patches = torch.tensor([[[2.0, 0], [0, 3.0]]])
        actual = patch_evidence(patches, torch.tensor([[4.0, 0]]), torch.tensor([[-5.0, 0]]), topk=1)
        expected = response_evidence(torch.tensor([[1.0, 0]]), torch.tensor([[-1.0, 0]]), topk=1)
        torch.testing.assert_close(actual, expected)

    def test_multiplicative_admission_with_threshold(self):
        embedding = self.embedding(threshold=0.1)
        with torch.no_grad():
            for layer in (embedding.semantic_gate, embedding.visual_gate):
                layer.weight.zero_()
                layer.bias.zero_()
        result = embedding.details(torch.tensor([1, 2]))
        expected = (0.25 * embedding.spectral.spectral_scale - 0.1).relu().expand(2, -1)
        torch.testing.assert_close(result["coefficient"], expected)
        torch.testing.assert_close(result["admitted"], expected * result["residual"])

    def test_unsupported_directions_and_missing_images_land_exactly_zero(self):
        embedding = self.embedding(threshold=0.1)
        with torch.no_grad():
            embedding.landing[-1].weight.fill_(0.4)
            embedding.visual_gate.weight.zero_()
            embedding.visual_gate.bias.fill_(-100)
        result = embedding.details(torch.tensor([1, 2]))
        self.assertEqual(float(result["increment"].abs().sum()), 0)
        with torch.no_grad():
            embedding.visual_gate.bias.fill_(100)
            embedding.evidence_valid[1:3] = False
        result = embedding.details(torch.tensor([1, 2]))
        self.assertEqual(float(result["increment"].abs().sum()), 0)
        torch.testing.assert_close(result["enhanced"], result["base"])

    def test_protected_coordinates_bypass_all_admission_updates(self):
        embedding = self.embedding()
        with torch.no_grad():
            embedding.landing[-1].weight.normal_()
        result = embedding.details(torch.tensor([1, 2, 3]))
        torch.testing.assert_close(result["enhanced"][:, :3], result["base"][:, :3], atol=0, rtol=0)
        self.assertGreater(float(result["increment"][:, 3:].abs().sum()), 0)

    def test_padding_and_initial_behavior_identity(self):
        embedding = self.embedding()
        ids = torch.tensor([0, 1, 2])
        result = embedding.details(ids)
        torch.testing.assert_close(result["enhanced"], result["base"], atol=0, rtol=0)
        self.assertEqual(float(result["enhanced"][0].abs().sum()), 0)

    def test_no_interest_residual_means_no_landed_increment(self):
        embedding = TriSAGEEmbedding(self.gen, self.gen, self.evidence, embedding_dim=8,
                                     protected_dim=3, null_dim=3, adapter_hidden=12, dropout=0)
        with torch.no_grad():
            embedding.landing[-1].weight.normal_()
        self.assertEqual(float(embedding.details(torch.tensor([1, 2]))["increment"].abs().sum()), 0)

    def test_safety_objective_uses_landed_increment_and_behavior(self):
        delta = torch.tensor([[1., 2.], [3., 4.]], requires_grad=True)
        behavior = torch.tensor([[0., 1.], [1., 0.]], requires_grad=True)
        loss = safety_regularization(delta, behavior, 0.1, 0.2)
        torch.testing.assert_close(loss["amplitude"], torch.tensor(15.))
        torch.testing.assert_close(loss["dependence"], torch.tensor(30.))
        torch.testing.assert_close(loss["total"], torch.tensor(7.5))
        loss["total"].backward()
        self.assertTrue(torch.isfinite(delta.grad).all())

    def test_both_backbones_train_with_empty_histories_and_restore(self):
        for backbone in ("din", "deepfm"):
            model = CTRModel(self.embedding(), 4, backbone=backbone, hidden_dim=12, dropout=0)
            batch = {"item": torch.tensor([1, 2]), "user": torch.tensor([1, 0]),
                     "history": torch.tensor([[0, 0, 0], [0, 3, 4]])}
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
            result = model(batch)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(result["logits"], torch.tensor([0., 1.]))
            loss.backward()
            optimizer.step()
            self.assertGreater(float(model.item_embedding.landing[-1].weight.abs().sum()), 0)
            model.eval()
            expected = model(batch)["logits"]
            buffer = io.BytesIO()
            torch.save(model.state_dict(), buffer)
            buffer.seek(0)
            restored = CTRModel(self.embedding(), 4, backbone=backbone, hidden_dim=12, dropout=0)
            restored.load_state_dict(torch.load(buffer))
            restored.eval()
            torch.testing.assert_close(restored(batch)["logits"], expected, atol=0, rtol=0)

    def test_invalid_partitions_are_rejected(self):
        with self.assertRaises(ValueError):
            SpectralPartition(self.gen, 9, 3)


if __name__ == "__main__":
    unittest.main()
