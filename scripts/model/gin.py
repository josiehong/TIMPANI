# -*- coding: utf-8 -*-
#
# Modified version of gin.py
# Original version available at https://github.com/awslabs/dgl-lifesci/blob/master/python/dgllife/model/gnn/gin.py
#
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
#
# GIN
# pylint: disable= no-member, arguments-differ, invalid-name

import torch
import torch.nn as nn
import torch.nn.functional as F

from dgl.nn.pytorch import GINConv

__all__ = ["GIN"]


class GINLayer(nn.Module):
    def __init__(self, in_feats, out_feats, activation=F.relu, dropout=0.1):
        super(GINLayer, self).__init__()
        self.mlp = nn.Sequential(nn.Linear(in_feats, out_feats), nn.ReLU())
        self.conv = GINConv(self.mlp)
        self.activation = activation
        self.dropout = nn.Dropout(dropout)

    def reset_parameters(self):
        for m in self.mlp:
            if hasattr(m, "reset_parameters"):
                m.reset_parameters()

    def forward(self, g, node_feats, edge_feats=None):
        h = self.conv(g, node_feats)
        if self.activation is not None:
            h = self.activation(h)
        h = self.dropout(h)
        return h


class GIN(nn.Module):
    def __init__(
        self, node_in_feats, edge_in_feats, num_layers=5, emb_dim=300, dropout=0.1
    ):
        super(GIN, self).__init__()
        self.project_node_feats = nn.Sequential(
            nn.Linear(node_in_feats, emb_dim), nn.ReLU()
        )
        self.gnn_layers = nn.ModuleList(
            [GINLayer(emb_dim, emb_dim, dropout=dropout) for _ in range(num_layers)]
        )

    def reset_parameters(self):
        self.project_node_feats[0].reset_parameters()
        for l in self.gnn_layers:
            l.reset_parameters()

    def forward(self, g, node_feats, edge_feats=None):
        node_feats = self.project_node_feats(node_feats)
        for l in self.gnn_layers:
            node_feats = l(g, node_feats, edge_feats)
        return node_feats
