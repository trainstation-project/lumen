from lumen.graph.tracing import prims


def computed(nodes, values, shape):
    values = list(values)
    for node in nodes:
        args = [values[i] for i in node["args"]]
        params = node["params"]
        if node["name"] == "full":
            params = {**params, "shape": shape}
        if node["name"] == "broadcast_in_dim":
            if tuple(args[0].shape) == tuple(shape):
                values.append(args[0])
                continue
            params = {"shape": shape, "broadcast_dimensions": (len(shape) - 1,)}
        values.append(prims.bind(node["name"], *args, **params))
    return values


def per_row(nodes, values, shapes):
    values = list(values)
    for node in nodes:
        args = [values[i] for i in node["args"]]
        name, params, shape = node["name"], node["params"], shapes[node["kind"]]
        if name in ("reduce_sum", "reduce_max"):
            if name == "reduce_sum":
                reduced = prims.reduce_sum(args[0], (1,), params["accum_dtype"])
            else:
                reduced = prims.reduce_max(args[0], (1,))
            values.append(prims.reshape(reduced, shape))
        elif name in ("broadcast_in_dim", "reshape"):
            x = args[0]
            values.append(x if tuple(x.shape) == shape else prims.broadcast_in_dim(x, shape, (0, 1)))
        elif name == "full":
            values.append(prims.full(shape, params["fill_value"], params["dtype"]))
        elif name == "iota":
            values.append(prims.iota(params["dtype"], shape, len(shape) - 1))
        else:
            values.append(prims.bind(name, *args, **params))
    return values
