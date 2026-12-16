// CPU-only check of serverz's Chat input against the reference prompts in tests/chat_golden.
#include "../tools/chat_input.h"
#include <fstream>
#include <iostream>
#include <iterator>

static void check(bool ok, const std::string& what) {
  if (!ok) throw std::runtime_error(what);
}

static void check_prompts(const Tokenizer& tokenizer, const std::string& family, chatinput::ModelTemplate model) {
  const std::string dir = "tests/chat_golden/";
  std::ifstream cases(dir + (model.qwen4 ? "render_q4.cases" : "render.cases"));
  check(cases.good(), "cannot open cases for " + family);
  std::string line;
  while (std::getline(cases, line)) {
    const auto tab = line.find('\t');
    check(tab != std::string::npos, "invalid render case");
    const auto name = family + "." + line.substr(0, tab);
    Json body = Json::parse(line.substr(tab + 1));
    if (body.has("preserve_thinking")) {  // the fixture's renderer option, as sent over HTTP
      Json kwargs = Json::object();
      kwargs.set("preserve_thinking", body["preserve_thinking"]);
      body.set("chat_template_kwargs", kwargs);
    }
    std::ifstream file(dir + "render/" + name + ".txt", std::ios::binary);
    check(file.good(), "missing golden for " + name);
    const std::string golden{std::istreambuf_iterator<char>(file), {}};
    const auto prompt = chatinput::render(body, tokenizer, model);
    check(prompt.tokens(tokenizer) == tokenizer.encode(golden, true), "wrong prompt tokens for " + name);
  }
}

int main(int argc, char** argv) try {
  if (argc != 2) throw std::runtime_error("usage: test_chat_input model.gguf (from the repository root)");
  const GgufFile model(argv[1]);
  const Tokenizer tokenizer(model);
  check_prompts(tokenizer, "q35", {});
  check_prompts(tokenizer, "q38", {.qwen38 = true});
  check_prompts(tokenizer, "q4", {.qwen4 = true, .can_preserve = true, .default_preserve = true});
  const Json ds = Json::parse(R"({"reasoning_effort":42,"messages":[{"role":"user","content":"Hi"}]})");
  check(chatinput::render(ds, tokenizer, {.ds41 = true}).text ==
            deepseek::render(ds["messages"], Json(), true, Json(42)), "DeepSeek prompt or reasoning effort");
  const Json body = Json::parse(R"({"messages":[{"role":"unknown","content":"Hello"}]})");
  bool rejected = false;
  try {
    chatinput::render(body, tokenizer, {.inkling = true});
  } catch (const std::exception& e) {
    check(std::string(e.what()).find("Unknown message role: unknown") != std::string::npos, e.what());
    rejected = true;
  }
  check(rejected, "template error did not reach the caller");
  std::cout << "test_chat_input: all passed\n";
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
