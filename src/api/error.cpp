#include "api/error.hpp"

#include <exception>
#include <new>
#include <stdexcept>

#include "core/work_budget.hpp"
#include "generativeqc/generativeqc.hpp"
#include "methods/method.hpp"

namespace generativeqc::api {

generativeqc_status map_exception(std::string* detail) noexcept {
  try {
    throw;
  } catch (const methods::MethodError& error) {
    set_detail_nothrow(detail, error.what());
    return error.status();
  } catch (const generativeqc::Error& error) {
    set_detail_nothrow(detail, error.what());
    return error.status();
  } catch (const core::WorkLimitError& error) {
    set_detail_nothrow(detail, error.what());
    return GENERATIVEQC_STATUS_RESOURCE_LIMIT;
  } catch (const std::bad_alloc& error) {
    set_detail_nothrow(detail, error.what());
    return GENERATIVEQC_STATUS_OUT_OF_MEMORY;
  } catch (const std::invalid_argument& error) {
    set_detail_nothrow(detail, error.what());
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  } catch (const std::exception& error) {
    set_detail_nothrow(detail, error.what());
    return GENERATIVEQC_STATUS_NUMERICAL_FAILURE;
  } catch (...) {
    set_detail_nothrow(detail, "unknown internal exception");
    return GENERATIVEQC_STATUS_INTERNAL_ERROR;
  }
}

}  // namespace generativeqc::api
