#include "fet/layers.hpp"

namespace fet {

EmbeddingModule::EmbeddingModule(const FEConfig& cfg, std::mt19937& rng)
    : params(cfg.vocab_size, cfg.block_size, cfg.n_embed, rng),
      rms_norm(cfg.n_embed),
      fe_layer(cfg.inference_steps, cfg.local_lr, cfg.update_bias, cfg.internal_energy_fn) {}

void EmbeddingModule::save(std::ofstream& os) const {
    params.save(os);
    rms_norm.save(os);
    fe_layer.save(os);
}

EmbeddingModule EmbeddingModule::load(std::ifstream& is) {
    EmbeddingModule m;
    m.params = EmbeddingParams::load(is);
    m.rms_norm = RMSNormParams::load(is);
    m.fe_layer = FELayer::load(is);
    return m;
}

AttentionModule::AttentionModule(const FEConfig& cfg, std::mt19937& rng)
    : num_heads(cfg.num_heads),
      n_embed(cfg.n_embed),
      head_dim(cfg.head_dim()),
      q(cfg.n_embed, cfg.n_embed, rng),
      k(cfg.n_embed, cfg.n_embed, rng),
      v(cfg.n_embed, cfg.n_embed, rng),
      output(cfg.n_embed, cfg.n_embed, rng),
      fe_qkv(cfg.inference_steps, cfg.local_lr, cfg.update_bias, cfg.internal_energy_fn, cfg.num_heads, cfg.n_embed),
      fe_output(cfg.inference_steps, cfg.local_lr, cfg.update_bias, cfg.internal_energy_fn) {}

void AttentionModule::save(std::ofstream& os) const {
    os.write(reinterpret_cast<const char*>(&num_heads), sizeof(num_heads));
    os.write(reinterpret_cast<const char*>(&n_embed), sizeof(n_embed));
    os.write(reinterpret_cast<const char*>(&head_dim), sizeof(head_dim));
    q.save(os);
    k.save(os);
    v.save(os);
    output.save(os);
    fe_qkv.save(os);
    fe_output.save(os);
}

AttentionModule AttentionModule::load(std::ifstream& is) {
    AttentionModule m;
    is.read(reinterpret_cast<char*>(&m.num_heads), sizeof(m.num_heads));
    is.read(reinterpret_cast<char*>(&m.n_embed), sizeof(m.n_embed));
    is.read(reinterpret_cast<char*>(&m.head_dim), sizeof(m.head_dim));
    m.q = LinearParams::load(is);
    m.k = LinearParams::load(is);
    m.v = LinearParams::load(is);
    m.output = LinearParams::load(is);
    m.fe_qkv = FELayer::load(is);
    m.fe_output = FELayer::load(is);
    return m;
}

FeedForwardModule::FeedForwardModule(const FEConfig& cfg, std::mt19937& rng)
    : fc1(cfg.n_embed, 4 * cfg.n_embed, rng),
      fc2(4 * cfg.n_embed, cfg.n_embed, rng),
      fe_layer1(cfg.inference_steps, cfg.local_lr, cfg.update_bias, cfg.internal_energy_fn),
      fe_layer2(cfg.inference_steps, cfg.local_lr, cfg.update_bias, cfg.internal_energy_fn) {}

void FeedForwardModule::save(std::ofstream& os) const {
    fc1.save(os);
    fc2.save(os);
    fe_layer1.save(os);
    fe_layer2.save(os);
}

FeedForwardModule FeedForwardModule::load(std::ifstream& is) {
    FeedForwardModule m;
    m.fc1 = LinearParams::load(is);
    m.fc2 = LinearParams::load(is);
    m.fe_layer1 = FELayer::load(is);
    m.fe_layer2 = FELayer::load(is);
    return m;
}

TransformerStage::TransformerStage(const FEConfig& cfg, std::mt19937& rng)
    : ln1(cfg.n_embed),
      attn(cfg, rng),
      ln2(cfg.n_embed),
      mlp(cfg, rng) {}

void TransformerStage::save(std::ofstream& os) const {
    ln1.save(os);
    attn.save(os);
    ln2.save(os);
    mlp.save(os);
}

TransformerStage TransformerStage::load(std::ifstream& is) {
    TransformerStage s;
    s.ln1 = RMSNormParams::load(is);
    s.attn = AttentionModule::load(is);
    s.ln2 = RMSNormParams::load(is);
    s.mlp = FeedForwardModule::load(is);
    return s;
}

ProjectionHead::ProjectionHead(const FEConfig& cfg, std::mt19937& rng)
    : output(cfg.n_embed, cfg.vocab_size, rng),
      fe_layer(cfg.inference_steps, cfg.local_lr, cfg.update_bias, cfg.output_energy_fn) {}

void ProjectionHead::save(std::ofstream& os) const {
    output.save(os);
    fe_layer.save(os);
}

ProjectionHead ProjectionHead::load(std::ifstream& is) {
    ProjectionHead p;
    p.output = LinearParams::load(is);
    p.fe_layer = FELayer::load(is);
    return p;
}

} // namespace fet

