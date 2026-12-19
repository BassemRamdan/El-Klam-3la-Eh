"use client";

import React from "react";
import { motion } from "framer-motion";
import { SectionTitle } from "./ui";
import { SpotlightCard } from "./ui21st";
import { LineChart } from "./LineChart";

const col = (rows: any[], key: string): number[] => rows.map((r) => Number(r[key]));

export function ModelsSection({ data }: { data: any }) {
  const tc = data?.training_curves ?? {};
  const scratch: any[] = tc.scratch ?? [];
  const hfLid: any[] = tc.hf_lid ?? [];
  const hfSent: any[] = tc.hf_sent ?? [];
  const mt: any[] = tc.multitask ?? [];
  const hp: any[] = data?.hp_search ?? [];
  const weights: any[] = data?.weighting_search ?? [];

  const arch = [
    {
      title: "Model 1 · Transformer built from scratch",
      tag: "3.59M params",
      body:
        "Every part is written in plain PyTorch: sinusoidal positional encoding, scaled dot-product attention, multi-head attention, feed-forward blocks, encoder and decoder stacks, padding and causal masks. No nn.Transformer or nn.MultiheadAttention (a test scans the source to enforce this). It tags each word with AR, EN or OTHER_NE using a word vocabulary.",
    },
    {
      title: "Model 2 · Fine-tuned AraBERTv02-Large-Twitter, two separate models",
      tag: "406.2M trainable / 742M total",
      body:
        "aubmindlab/bert-large-arabertv02-twitter (24 layers, hidden=1024, 60M Arabic dialects & tweets, frozen embeddings + bottom 8 layers) is fine-tuned twice: once as a token LID tagger (word_ids() first-subword alignment) and once for sentiment using CLS+Mean pooling, smoothed class weights (p=0.15), label smoothing (0.05), hashtag/RT cleaning, and cosine LR.",
    },
    {
      title: "Model 3 · Shared encoder + LID, Sentiment & Dialect heads",
      tag: "204.3M trainable / 371.2M total",
      body:
        "A single AraBERTv02-Large-Twitter encoder (embeddings + bottom 8 layers frozen) feeds a token LID head, CLS+Mean Sentiment MLP, and a 5-class Dialect Auxiliary Head (msa, egypt, gulf, levant, magreb). Task-pure batches isolate gradients cleanly across LID and Sentiment+Dialect while cutting trainable parameters by 49.7%.",
    },
  ];

  const config = [
    ["Model 1", "AdamW, lr 3e-4, warmup 10% then linear decay, batch 32, 15 epochs max, patience 3, clip 1.0, d=128, 4 heads, 2 layers"],
    ["Model 2", "AraBERTv02-Large-Twitter (frozen emb + 8 layers), cosine LR 1.8e-5 (head 1e-4), CLS+Mean, weights p=0.15 + 0.05 smoothing, eff. bs=32"],
    ["Model 3", "Shared AraBERTv02-Large-Twitter + Dialect Aux Head (λ=0.35), cosine LR 1.8e-5 (head 1e-4), temp sampling (α=0.5), eff. bs=32, 4 epochs"],
  ];

  return (
    <section id="models" className="scroll-mt-24 space-y-6">
      <SectionTitle
        eyebrow="Models & training"
        title="Three approaches, one fixed data contract"
        subtitle="All models read the same JSONL splits (seed 42), so differences come from the architecture, not the data."
      />

      <div className="grid gap-4 lg:grid-cols-3">
        {arch.map((a, i) => (
          <motion.div
            key={a.title}
            initial={{ opacity: 0, y: 12 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: i * 0.06 }}
          >
            <SpotlightCard borderBeam={i === 2} className="h-full">
              <div className="mb-2 inline-block rounded-full bg-sage-500/15 px-2.5 py-0.5 font-mono text-[11px] font-bold text-sage-600">
                {a.tag}
              </div>
              <h3 className="text-base font-extrabold text-ink-900">{a.title}</h3>
              <p className="mt-2 text-xs leading-relaxed text-ink-700">{a.body}</p>
            </SpotlightCard>
          </motion.div>
        ))}
      </div>

      <SpotlightCard hover={false}>
        <h3 className="mb-2 text-base font-extrabold text-ink-900">Training configuration</h3>
        <table className="w-full text-left text-xs">
          <tbody>
            {config.map((r) => (
              <tr key={r[0]} className="border-t border-ink-900/5 first:border-0">
                <td className="w-24 p-2 font-bold text-ink-900">{r[0]}</td>
                <td className="p-2 text-ink-700">{r[1]}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </SpotlightCard>

      <div className="grid gap-4 lg:grid-cols-2">
        {scratch.length > 0 && (
          <SpotlightCard hover={false}>
            <LineChart
              title="Model 1 · train vs validation loss"
              xs={col(scratch, "epoch")}
              series={[
                { label: "train", values: col(scratch, "train_loss"), color: "#0B6E7D" },
                { label: "validation", values: col(scratch, "val_loss"), color: "#DF5333", dashed: true },
              ]}
            />
            <p className="mt-2 text-[11px] text-ink-500">
              Both losses keep falling and stay close (final 0.048 vs 0.072), so no overfitting signal.
            </p>
          </SpotlightCard>
        )}
        {hfLid.length > 0 && (
          <SpotlightCard hover={false}>
            <LineChart
              title="Model 2 · LID train vs validation loss"
              xs={col(hfLid, "epoch")}
              series={[
                { label: "train", values: col(hfLid, "train_loss"), color: "#0B6E7D" },
                { label: "validation", values: col(hfLid, "val_loss"), color: "#DF5333", dashed: true },
              ]}
            />
          </SpotlightCard>
        )}
        {hfSent.length > 0 && (
          <SpotlightCard hover={false}>
            <LineChart
              title="Model 2 · sentiment train vs validation loss"
              xs={col(hfSent, "epoch")}
              series={[
                { label: "train", values: col(hfSent, "train_loss"), color: "#0B6E7D" },
                { label: "validation", values: col(hfSent, "val_loss"), color: "#DF5333", dashed: true },
              ]}
            />
            <p className="mt-2 text-[11px] text-ink-500">
              Validation Macro-F1 climbs to 0.7539 at epoch 3 (76.92% Val Acc; Test 70.77% Acc / 0.6693 Macro-F1) using CLS+Mean pooling and 0.05 label smoothing.
            </p>
          </SpotlightCard>
        )}
        {mt.length > 0 && (
          <SpotlightCard hover={false}>
            <LineChart
              title="Model 3 · sentiment head loss (joint training)"
              xs={col(mt, "epoch")}
              series={[
                { label: "train", values: col(mt, "train_sent_loss"), color: "#0B6E7D" },
                { label: "validation", values: col(mt, "val_sent_loss"), color: "#DF5333", dashed: true },
              ]}
            />
            <p className="mt-2 text-[11px] text-ink-500">Joint Sentiment + Dialect Head converges cleanly to 0.7462 val Macro-F1 at epoch 2 (test 70.24% Acc / 0.6681 F1, 67.6% Gulf Acc).</p>
          </SpotlightCard>
        )}
      </div>

      {hp.length > 0 && (
        <SpotlightCard hover={false}>
          <h3 className="mb-2 text-base font-extrabold text-ink-900">Model 1 hyperparameter search (4 epochs each)</h3>
          <div className="scroll-thin overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="bg-sand-200 text-ink-700">
                <tr>
                  <th className="p-2">Run</th>
                  <th className="p-2">d_model</th>
                  <th className="p-2">Heads</th>
                  <th className="p-2">Layers</th>
                  <th className="p-2">d_ff</th>
                  <th className="p-2">Dropout</th>
                  <th className="p-2">LR</th>
                  <th className="p-2">Val macro-F1</th>
                </tr>
              </thead>
              <tbody>
                {hp.map((r) => (
                  <tr key={r.run} className="border-t border-ink-900/5">
                    <td className="p-2 font-semibold">{r.run}</td>
                    <td className="p-2">{r.d_model}</td>
                    <td className="p-2">{r.num_heads}</td>
                    <td className="p-2">{r.num_layers}</td>
                    <td className="p-2">{r.d_ff}</td>
                    <td className="p-2">{r.dropout}</td>
                    <td className="p-2">{r.learning_rate}</td>
                    <td className="p-2 font-mono font-bold text-sage-600">{Number(r.best_val_macro_f1).toFixed(4)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </SpotlightCard>
      )}

      {weights.length > 0 && (
        <SpotlightCard hover={false}>
          <h3 className="mb-1 text-base font-extrabold text-ink-900">Model 3 loss-weighting and sampling study</h3>
          <p className="mb-2 text-xs text-ink-500">Same seed and 3 epochs. Selection score is the mean of LID and sentiment macro-F1 on full validation sets.</p>
          <div className="scroll-thin overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="bg-sand-200 text-ink-700">
                <tr>
                  <th className="p-2">Experiment</th>
                  <th className="p-2">Weighting</th>
                  <th className="p-2">λ LID / λ sent</th>
                  <th className="p-2">Sampling</th>
                  <th className="p-2">LID F1</th>
                  <th className="p-2">Sent F1</th>
                  <th className="p-2">Score</th>
                </tr>
              </thead>
              <tbody>
                {weights.map((r) => (
                  <tr key={r.experiment_id} className="border-t border-ink-900/5">
                    <td className="p-2 font-semibold">{r.experiment_id}</td>
                    <td className="p-2">{r.weighting_strategy}</td>
                    <td className="p-2">{r.lambda_lid} / {r.lambda_sent}</td>
                    <td className="p-2">{r.sampling_strategy}</td>
                    <td className="p-2 font-mono">{r.lid_token_f1}</td>
                    <td className="p-2 font-mono">{r.sent_macro_f1}</td>
                    <td className="p-2 font-mono font-bold text-sage-600">{r.combined_score}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </SpotlightCard>
      )}
    </section>
  );
}
