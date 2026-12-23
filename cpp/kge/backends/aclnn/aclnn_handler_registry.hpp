#pragma once
// Shared ACLNN backend registry entry point.
#include "progressive_handler_registry.hpp"
#include "aclnn_primitive_backend.hpp"
namespace kge::aclnn {
using HandlerRegistry = kge::progressive::HandlerRegistry;
using PrimitiveInterpreter = kge::progressive::PrimitiveInterpreter;
using Handler = kge::progressive::PrimitiveHandler;
}
