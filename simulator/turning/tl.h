// SPDX-License-Identifier: EPL-2.0
// Copyright (c) 2026 Saurav Rekapalli
// Lights, inputs and the policy network on top of the turning simulator.
#pragma once
#include <stdint.h>
#define NP 6          // greens: north-south, east-west, then one road alone (from the top, right, bottom, left)
#define NC 29         // cells of 13.89 m on the road into the light
#define NF 14         // cells of the roads around it
#define NL 13         // overlapping bins for the length of a road, 100 to 400 m
#define FA 265        // numbers per approach
#define FO (2 * NC)   // the opposing approach's cars and left turns, copied from its own numbers
#define FT (FA + FO)
#define FL 3
#define OBS (4 * FA)
void an_set(int which, int e1, int e, int h, const float *w1, const float *b1, const float *w2, const float *b2, const float *wg, const float *ws, const float *wx, const float *wl, const float *b3, const float *w4, double hold);
void an_logits(const float *obs, int phase, float *z);
float an_value(const float *obs, int phase);
