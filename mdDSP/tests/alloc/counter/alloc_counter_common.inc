// Shared by both backends (included, not compiled on its own).
namespace mddsp::alloc_counter {
namespace {
void* volatile g_escaped = nullptr;
}
void* escape_raw(void* p) noexcept {
    g_escaped = p;
    return g_escaped;
}
}  // namespace mddsp::alloc_counter
