"""Offline checks at the provider boundary, using only simulated responses."""

from unittest.mock import Mock, patch

from runtime.search import SearchTool


def test_searxng_uses_indexed_excerpt_without_fetching_result_url():
    response = Mock()
    response.json.return_value = {
        "results": [
            {
                "url": "https://index.test/news",
                "title": "News",
                "content": "indexed excerpt",
            }
        ]
    }
    with (
        patch.dict("os.environ", {}, clear=True),
        patch("runtime.search.requests.get", return_value=response) as get,
    ):
        payload = SearchTool().run(
            {
                "input": "q",
                "backend": "searxng",
                "mode": "structured",
                "fetch_full_page": True,
            }
        )
    assert get.call_count == 1
    assert payload["results"] == [
        {
            "url": "https://index.test/news",
            "content": "indexed excerpt",
            "title": "News",
        }
    ]


def test_perplexity_attributes_only_source_specific_snippets():
    response = Mock()
    body = {"results": [{"url": "https://one.test", "snippet": ""}]}
    response.json.return_value = body
    with (
        patch.dict("os.environ", {}, clear=True),
        patch("runtime.search.requests.post", return_value=response) as post,
    ):
        tool = SearchTool(perplexity_key="dummy")
        args = {"input": "q", "backend": "perplexity", "mode": "structured"}
        assert not tool.run(args)["results"]
        assert post.call_args.args == ("https://api.perplexity.ai/search",)
        assert post.call_args.kwargs["json"] == {"query": "q", "max_results": 5}
        body["results"] = [
            {"url": "https://one.test", "title": "One", "snippet": "excerpt"}
        ]
        result = tool.run(args)
        assert result["answer"] is None
        assert result["results"] == [
            {"url": "https://one.test", "title": "One", "content": "excerpt"}
        ]


def test_structured_provider_failure_does_not_echo_error_details():
    with (
        patch.dict("os.environ", {}, clear=True),
        patch.object(
            SearchTool,
            "_structured_search",
            side_effect=ValueError("sensitive-provider-details"),
        ),
    ):
        tool = SearchTool()
        try:
            tool.run({"query": "q", "mode": "structured"})
        except RuntimeError as error:
            assert "sensitive-provider-details" not in str(error)
        else:
            raise AssertionError("structured callers must see a provider failure")
